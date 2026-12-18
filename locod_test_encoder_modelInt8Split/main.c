/* ==========================================================================
 * main.c -- int8 spatial + CPU/PL split encoder driver
 * ==========================================================================
 * Split architecture:
 *   for each spatial layer 0/2/4/6:
 *     1) start PL accelerator on output channels [0, pl_ch)  (16-channel
 *        lanes in accel.c, asynchronous LoCod FPGA call)
 *     2) CPU computes the complementary channels [pl_ch, cout) in parallel
 *        with the PL (NEON on the ARM)
 *     3) wait for PL, then run the float GDN stage on CPU
 *   layer 6 result is copied to result->out (latents).
 *
 * Command line: ./run_encoder [image] [cpu|<percent 0..100>]
 *   default split percentage = 67 (PL gets rounded-down multiple of 16
 *   channels per layer; "cpu" runs the full-CPU reference path for comparison)
 * ========================================================================== */
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <pthread.h>

#include "io.h"

#ifndef LOCOD_FPGA
#if defined(__has_include) && __has_include("locod.h")
#  include "locod.h"
#  define LOCOD_HW_BUILD 1
#else
#  include "locod_host.h"
#  define LOCOD_HW_BUILD 0
#endif
#include "packet_codec.h"
#include "packet_codec_cdf.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#if LOCOD_HW_BUILD
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <unistd.h>
#  ifndef DMA_BASE_ADDR
#    define DMA_BASE_ADDR 0x1E000000u
#  endif
#endif

static long long ts_ns(struct timespec a, struct timespec b)
{
    return (long long)(b.tv_sec - a.tv_sec) * 1000000000LL
         + (long long)(b.tv_nsec - a.tv_nsec);
}

static int load_image_rgb64(const char *path, float *dst)
{
    int w, h, n;
    unsigned char *rgb = stbi_load(path, &w, &h, &n, 3);
    if (!rgb) {
        fprintf(stderr, "stb_image: cannot load '%s': %s\n",
                path, stbi_failure_reason());
        return -1;
    }
    if (w == 64 && h == 64) {
        for (int y = 0; y < 64; ++y)
            for (int x = 0; x < 64; ++x)
                for (int c = 0; c < 3; ++c)
                    dst[((size_t)c * 64 + (size_t)y) * 64 + (size_t)x] =
                        (float)rgb[((size_t)y * (size_t)w + (size_t)x) * 3 + (size_t)c] / 255.0f;
    } else {
        for (int y = 0; y < 64; ++y) {
            float fy = ((float)y + 0.5f) * (float)h / 64.0f - 0.5f;
            int y0 = (int)floorf(fy);
            float ty = fy - (float)y0;
            int y1 = y0 + 1;
            if (y0 < 0) y0 = 0;
            if (y0 > h - 1) y0 = h - 1;
            if (y1 < 0) y1 = 0;
            if (y1 > h - 1) y1 = h - 1;
            for (int x = 0; x < 64; ++x) {
                float fx = ((float)x + 0.5f) * (float)w / 64.0f - 0.5f;
                int x0 = (int)floorf(fx);
                float tx = fx - (float)x0;
                int x1 = x0 + 1;
                if (x0 < 0) x0 = 0;
                if (x0 > w - 1) x0 = w - 1;
                if (x1 < 0) x1 = 0;
                if (x1 > w - 1) x1 = w - 1;
                for (int c = 0; c < 3; ++c) {
                    float v00 = (float)rgb[((size_t)y0 * (size_t)w + (size_t)x0) * 3 + (size_t)c];
                    float v01 = (float)rgb[((size_t)y0 * (size_t)w + (size_t)x1) * 3 + (size_t)c];
                    float v10 = (float)rgb[((size_t)y1 * (size_t)w + (size_t)x0) * 3 + (size_t)c];
                    float v11 = (float)rgb[((size_t)y1 * (size_t)w + (size_t)x1) * 3 + (size_t)c];
                    float v = (1.0f - ty) * ((1.0f - tx) * v00 + tx * v01) +
                              ty * ((1.0f - tx) * v10 + tx * v11);
                    dst[((size_t)c * 64 + (size_t)y) * 64 + (size_t)x] = v / 255.0f;
                }
            }
        }
    }
    stbi_image_free(rgb);
    return 0;
}

/* ---- dual-core CPU helpers ------------------------------------------- */
struct spatial_job {
    float *ws;
    int layer, tile_begin, tile_end, c_begin, c_end, use_tiles;
};
static void *spatial_worker(void *arg)
{
    struct spatial_job *j = (struct spatial_job *)arg;
    if (j->use_tiles)
        forward_cpu_spatial_tiles(j->ws, j->layer, j->tile_begin, j->tile_end,
                                  j->c_begin, j->c_end);
    else
        forward_cpu_spatial(j->ws, j->layer, j->c_begin, j->c_end);
    return NULL;
}

static void run_cpu_spatial_dual(float *ws, int layer, int c_begin, int c_end)
{
    if (c_begin >= c_end) return;
    int ntiles = (layer == 2) ? 16 : ((layer == 4) ? 4 : 1);
    if (ntiles >= 2) {
        int mid = ntiles / 2;
        struct spatial_job job = { ws, layer, 0, mid, c_begin, c_end, 1 };
        pthread_t th;
        if (pthread_create(&th, NULL, spatial_worker, &job) == 0) {
            forward_cpu_spatial_tiles(ws, layer, mid, ntiles, c_begin, c_end);
            pthread_join(th, NULL);
        } else {
            forward_cpu_spatial_tiles(ws, layer, 0, ntiles, c_begin, c_end);
        }
    } else {
        int nblocks = (c_end - c_begin) / 16;
        if (nblocks >= 2) {
            int cmid = c_begin + (nblocks / 2) * 16;
            struct spatial_job job = { ws, layer, 0, 1, c_begin, cmid, 0 };
            pthread_t th;
            if (pthread_create(&th, NULL, spatial_worker, &job) == 0) {
                forward_cpu_spatial(ws, layer, cmid, c_end);
                pthread_join(th, NULL);
            } else {
                forward_cpu_spatial(ws, layer, c_begin, c_end);
            }
        } else {
            forward_cpu_spatial(ws, layer, c_begin, c_end);
        }
    }
}

struct gdn_job { float *ws; int stage, p_begin, p_end; };
static void *gdn_worker(void *arg)
{
    struct gdn_job *j = (struct gdn_job *)arg;
    forward_cpu_gdn_range(j->ws, j->stage, j->p_begin, j->p_end);
    return NULL;
}
static void run_cpu_gdn_dual(float *ws, int stage)
{
    int hw = (stage == 1) ? 1024 : (stage == 3 ? 256 : 64);
    int mid = hw / 2;
    struct gdn_job job = { ws, stage, 0, mid };
    pthread_t th;
    if (pthread_create(&th, NULL, gdn_worker, &job) == 0) {
        forward_cpu_gdn_range(ws, stage, mid, hw);
        pthread_join(th, NULL);
    } else {
        forward_cpu_gdn_range(ws, stage, 0, hw);
    }
}

/* One spatial layer: PL handles [0, pl_ch), CPU handles [pl_ch, cout)
 * concurrently on hardware (synchronously on desktop). */
static void run_spatial_layer(int layer, int cout, int pl_ch,
                              struct param_encoder *p, struct result_encoder *r,
                              float *ws, double *t_cpu, double *t_layer)
{
    p->layer = (uint32_t)layer;
    p->c_start = 0;
    p->c_end = (uint32_t)pl_ch;

    struct timespec t0, t1, t2, t3;
    clock_gettime(CLOCK_MONOTONIC, &t0);
#if LOCOD_HW_BUILD
    if (pl_ch > 0) {
        if (layer == 0) {
            FPGA(forward, p, r, 0);
        } else {
            cp_param_and_result_to_accel_memory(p, r, 0);
            start_accelerator(0);
        }
    }
#else
    if (pl_ch > 0)
        forward(p, r);
#endif
    clock_gettime(CLOCK_MONOTONIC, &t1);

    if (pl_ch < cout)
        run_cpu_spatial_dual(ws, layer, pl_ch, cout);
    clock_gettime(CLOCK_MONOTONIC, &t2);

#if LOCOD_HW_BUILD
    if (pl_ch > 0)
        wait_accelerator(r, 0);
#endif
    __sync_synchronize();
    clock_gettime(CLOCK_MONOTONIC, &t3);

    if (t_cpu) *t_cpu += ts_ns(t1, t2) / 1e9;
    if (t_layer) *t_layer += ts_ns(t0, t3) / 1e9;
    printf("  layer %d: PL ch [0,%d)  CPU ch [%d,%d)  start %.1f ms  cpu %.1f ms  wait %.1f ms  total %.1f ms\n",
           layer, pl_ch, pl_ch, cout,
           ts_ns(t0, t1) / 1e6, ts_ns(t1, t2) / 1e6, ts_ns(t2, t3) / 1e6,
           ts_ns(t0, t3) / 1e6);
}

static unsigned char cpu_arena[PL_WS_OFFSET + WS_SIZE];

int main(int argc, char **argv)
{
    static struct codec_in cin;
    static struct codec_packet cpkt, cpkt_cdf;
    static struct codec_out cout_r, cout_cdf;
    static struct result_encoder r;

#if LOCOD_HW_BUILD
    static struct param_encoder p_store;
#endif

    const char *img_path = (argc > 1) ? argv[1] : NULL;
    if (img_path && (strcmp(img_path, "-") == 0 || strcmp(img_path, "golden") == 0))
        img_path = NULL;
    int pl_pct = 67;
    int cpu_only = 0;
    if (argc > 2) {
        if (strcmp(argv[2], "cpu") == 0) {
            cpu_only = 1;
        } else {
            pl_pct = atoi(argv[2]);
            if (pl_pct < 0) pl_pct = 0;
            if (pl_pct > 100) pl_pct = 100;
        }
    }
    int local_cpu = cpu_only || (pl_pct == 0);

    struct param_encoder *p;
    float *ws;
#if LOCOD_HW_BUILD
    if (local_cpu) {
        p = (struct param_encoder *)cpu_arena;
        ws = (float *)(cpu_arena + PL_WS_OFFSET);
    } else {
        p = &p_store;
        ws = NULL;
    }
#else
    p = (struct param_encoder *)cpu_arena;
    ws = (float *)(cpu_arena + PL_WS_OFFSET);
#endif

    if (img_path) {
        if (load_image_rgb64(img_path, p->in) != 0)
            return 1;
    } else {
        for (size_t i = 0; i < ENC_IN_SIZE; ++i)
            p->in[i] = g_a_g_a_0_Conv_input_0[i];
    }
    p->w_off = PL_W_OFFSET;
    p->ws_off = PL_WS_OFFSET;

#if LOCOD_HW_BUILD
    if (!local_cpu) {
        int fd = open("/dev/mem", O_RDWR | O_SYNC);
        if (fd < 0) { perror("open /dev/mem"); return 1; }
        void *wmap = mmap(NULL, (size_t)W_BLOB_BYTES, PROT_READ | PROT_WRITE,
                          MAP_SHARED, fd, DMA_BASE_ADDR + PL_W_OFFSET);
        ws = (float *)mmap(NULL, (size_t)WS_SIZE, PROT_READ | PROT_WRITE,
                           MAP_SHARED, fd, DMA_BASE_ADDR + PL_WS_OFFSET);
        if (wmap == MAP_FAILED || ws == MAP_FAILED) {
            perror("mmap PL buffers"); close(fd); return 1;
        }
        memset(ws, 0, WS_SIZE);
        aidge_load_weights(wmap);
        close(fd);
        init_locod(1);
    }
#else
    if (!local_cpu)
        aidge_load_weights((void *)(cpu_arena + PL_W_OFFSET));
#endif

    for (size_t i = 0; i < ENC_IN_SIZE; ++i)
        ws[WS_IN_E + i] = p->in[i];
    __sync_synchronize();

    struct timespec t0, t1, t2, t3, t4, t5;
    double cpu_layer_s = 0.0, layer_total_s = 0.0;

    if (cpu_only) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        run_cpu_spatial_dual(ws, 0, 0, 192);
        run_cpu_gdn_dual(ws, 1);
        run_cpu_spatial_dual(ws, 2, 0, 192);
        run_cpu_gdn_dual(ws, 3);
        run_cpu_spatial_dual(ws, 4, 0, 192);
        run_cpu_gdn_dual(ws, 5);
        run_cpu_spatial_dual(ws, 6, 0, 320);
        forward_cpu_finish(ws, &r);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        cpu_layer_s = ts_ns(t0, t1) / 1e9;
    } else {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        int pl0 = ((192 * pl_pct / 100) / 16) * 16;
        int pl2 = ((192 * pl_pct / 100) / 16) * 16;
        int pl4 = ((192 * pl_pct / 100) / 16) * 16;
        int pl6 = ((320 * pl_pct / 100) / 16) * 16;

        run_spatial_layer(0, 192, pl0, p, &r, ws, &cpu_layer_s, &layer_total_s);
        run_cpu_gdn_dual(ws, 1);
        run_spatial_layer(2, 192, pl2, p, &r, ws, &cpu_layer_s, &layer_total_s);
        run_cpu_gdn_dual(ws, 3);
        run_spatial_layer(4, 192, pl4, p, &r, ws, &cpu_layer_s, &layer_total_s);
        run_cpu_gdn_dual(ws, 5);
        run_spatial_layer(6, 320, pl6, p, &r, ws, &cpu_layer_s, &layer_total_s);
        forward_cpu_finish(ws, &r);
        clock_gettime(CLOCK_MONOTONIC, &t1);
    }

    cin.latents = r.out;
    clock_gettime(CLOCK_MONOTONIC, &t2);
    CPU(pack_latents, &cin, &cpkt);
    clock_gettime(CLOCK_MONOTONIC, &t3);
    CPU(pack_latents_cdf, &cin, &cpkt_cdf);
    clock_gettime(CLOCK_MONOTONIC, &t4);
    (void)t5;

    const double pixels = (double)ENC_IN_SIZE / 3.0;
    const double raw_bytes = (double)ENC_IN_SIZE;
    long long fwd_ns = ts_ns(t0, t1);
    long long rice_ns = ts_ns(t2, t3);
    long long cdf_ns = ts_ns(t3, t4);

    printf("mode: %s%s\n", cpu_only ? "cpu-only" : "split",
           cpu_only ? "" : "");
    if (!cpu_only)
        printf("PL split: %d%% output channels, CPU spatial sum %.3f s, layer wall sum %.3f s\n",
               pl_pct, cpu_layer_s, layer_total_s);
    printf("after[0]=%f\n", r.out[0]);
    printf("CPU forward time : %.6f s\n", fwd_ns / 1e9);
    printf("CPU pack Rice    : %.3f ms\n", rice_ns / 1e6);
    printf("CPU pack LC02    : %.3f ms\n", cdf_ns / 1e6);
    printf("packet: %zu B  (%.2f bpp, %.1f:1 vs raw)\n",
           cpkt.len, cpkt.len * 8.0 / pixels, raw_bytes / cpkt.len);
    printf("packet_cdf: %zu B  (%.2f bpp, %.1f:1 vs raw, %.1f%% smaller)\n",
           cpkt_cdf.len, cpkt_cdf.len * 8.0 / pixels, raw_bytes / cpkt_cdf.len,
           cpkt.len ? 100.0 * (double)(cpkt.len - cpkt_cdf.len) / (double)cpkt.len : 0.0);

    FILE *f = fopen("/tmp/latents.bin", "wb");
    if (f) { fwrite(r.out, sizeof(float), ENC_OUT_SIZE, f); fclose(f); }
    FILE *pf = fopen("/tmp/compressed_latents.bin", "wb");
    if (pf) { fwrite(cpkt.data, 1, cpkt.len, pf); fclose(pf); }
    FILE *pfc = fopen("/tmp/compressed_latents_cdf.bin", "wb");
    if (pfc) { fwrite(cpkt_cdf.data, 1, cpkt_cdf.len, pfc); fclose(pfc); }

    if (unpack_latents(&cpkt, &cout_r) != 0)
        printf("unpack FAILED\n");
    else
        printf("unpack OK, q[0] = %d (vs round(y[0]) = %d)\n",
               cout_r.q[0], (int)nearbyintf(r.out[0]));
    if (cpkt_cdf.len > 0) {
        if (unpack_latents_cdf(&cpkt_cdf, &cout_cdf) != 0)
            printf("unpack_cdf FAILED\n");
        else
            printf("unpack_cdf OK, q[0] = %d (vs round(y[0]) = %d)\n",
                   cout_cdf.q[0], (int)nearbyintf(r.out[0]));
    }

    if (!local_cpu)
        deinit_locod();
    return 0;
}
#endif /* !LOCOD_FPGA */

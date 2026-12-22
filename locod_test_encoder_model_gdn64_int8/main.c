/* ==========================================================================
 * main.c -- GDN64 int8 split driver (PL conv2 + conv4, PS rest)
 * ==========================================================================
 * PL  : conv2 (q1 uint8 [128,32,32] -> f1 float [128,16,16])
 *       conv4 (q2 uint8 [128,16,16] -> f2 float [128,8,8])
 * PS  : quant, conv0, GDN0/1/2, quant1/2/3, conv6
 *
 * Usage: ./bin/run_encoder [image.png] [iters]
 * ========================================================================== */
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#include "io.h"
#include "g_a_gdn64_int8.h"

void gdn64_opt_conv0(const uint8_t *x, float *y);
void gdn64_opt_conv6(const uint8_t *x, float *y);

#ifndef LOCOD_FPGA
#if defined(__has_include) && __has_include("locod.h")
#  include "locod.h"
#  define LOCOD_HW_BUILD 1
#else
#  include "locod_host.h"
#  define LOCOD_HW_BUILD 0
#endif
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "packet_codec.h"
#include "packet_codec_cdf.h"

#if LOCOD_HW_BUILD
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <unistd.h>
#  ifndef DMA_BASE_ADDR
#    define DMA_BASE_ADDR 0x1E000000u
#  endif
#endif

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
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
                    dst[((size_t)c * 64u + (size_t)y) * 64u + (size_t)x] =
                        (float)rgb[((size_t)y * (size_t)w + (size_t)x) * 3u + (size_t)c] / 255.0f;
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
                    float v00 = (float)rgb[((size_t)y0 * (size_t)w + (size_t)x0) * 3u + (size_t)c];
                    float v01 = (float)rgb[((size_t)y0 * (size_t)w + (size_t)x1) * 3u + (size_t)c];
                    float v10 = (float)rgb[((size_t)y1 * (size_t)w + (size_t)x0) * 3u + (size_t)c];
                    float v11 = (float)rgb[((size_t)y1 * (size_t)w + (size_t)x1) * 3u + (size_t)c];
                    float v = (1.0f - ty) * ((1.0f - tx) * v00 + tx * v01) +
                              ty * ((1.0f - tx) * v10 + tx * v11);
                    dst[((size_t)c * 64u + (size_t)y) * 64u + (size_t)x] = v / 255.0f;
                }
            }
        }
    }
    stbi_image_free(rgb);
    return 0;
}

/* One PL accelerator instance handles conv2/conv4 selected by p->layer. */
static void run_pl_layer(uint32_t layer, struct param_encoder *p,
                         struct result_encoder *r)
{
    p->layer = layer;
#if LOCOD_HW_BUILD
    /* Make CPU writes to the shared DDR workspace visible before PL starts. */
    __sync_synchronize();
    /* LoCod FPGA() maps a new DMA address every call; map once and reuse it. */
    static int accel_mapped = 0;
    if (!accel_mapped) {
        FPGA(forward, p, r, 0);
        accel_mapped = 1;
    } else {
        cp_param_and_result_to_accel_memory(p, r, 0);
        start_accelerator(0);
    }
    wait_accelerator(r, 0);
    /* Ensure PL DDR writes are visible before CPU reads them back. */
    __sync_synchronize();
#else
    (void)layer;
    forward(p, r);
#endif
}

static unsigned char cpu_arena[PL_WS_OFFSET + WS_SIZE];
static uint8_t q0_buf[3u * 64u * 64u];
static float f0_buf[128u * 32u * 32u];
static uint8_t q3_buf[128u * 8u * 8u];

int main(int argc, char **argv)
{
    static float out[ENC_OUT_SIZE];
    static float refout[ENC_OUT_SIZE];
    static struct result_encoder r;
    static struct codec_in cin;
    static struct codec_packet cpkt, cpkt_cdf;
    static struct codec_out cout, cout_cdf;

    const char *image = (argc > 1) ? argv[1]
                                   : "../DataSet/test/0300724_000.png";
    int iters = (argc > 2) ? atoi(argv[2]) : 5;
    if (iters < 1) iters = 1;

    struct param_encoder *p;
    unsigned char *ws;
#if LOCOD_HW_BUILD
    static struct param_encoder p_store;
    p = &p_store;
    {
        int fd = open("/dev/mem", O_RDWR | O_SYNC);
        if (fd < 0) { perror("open /dev/mem"); return 1; }
        void *wmap = mmap(NULL, (size_t)W_BLOB_BYTES, PROT_READ | PROT_WRITE,
                          MAP_SHARED, fd, DMA_BASE_ADDR + PL_W_OFFSET);
        ws = (unsigned char *)mmap(NULL, (size_t)WS_SIZE,
                                   PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                                   DMA_BASE_ADDR + PL_WS_OFFSET);
        if (wmap == MAP_FAILED || ws == MAP_FAILED) {
            perror("mmap PL buffers");
            close(fd);
            return 1;
        }
        memset(ws, 0, WS_SIZE);
        aidge_load_weights(wmap);
        close(fd);
    }
#else
    p = (struct param_encoder *)cpu_arena;
    ws = cpu_arena + PL_WS_OFFSET;
    memset(cpu_arena, 0, sizeof cpu_arena);
    aidge_load_weights(cpu_arena + PL_W_OFFSET);
#endif
    p->w_off = PL_W_OFFSET;
    p->ws_off = PL_WS_OFFSET;
    if (load_image_rgb64(image, p->in) != 0)
        return 1;
    init_locod(1);

    /* One full CPU reference run for correctness check. */
    g_a_gdn64_forward(p->in, refout);

    double ps_sum = 0.0, pl_sum = 0.0, total_sum = 0.0;
    for (int it = 0; it < iters; ++it) {
        const double t_all0 = now_s();
        double t;

        t = now_s();
        gdn64_cpu_quant_in(p->in, q0_buf);
        gdn64_opt_conv0(q0_buf, f0_buf);
        gdn64_cpu_gdn(0, f0_buf);
        gdn64_cpu_quant(1, f0_buf, ws + WS_Q1_OFF);
        ps_sum += now_s() - t;

        t = now_s();
        run_pl_layer(2u, p, &r);
        pl_sum += now_s() - t;

        float *f1 = (float *)(void *)(ws + WS_F1_OFF);
        t = now_s();
        gdn64_cpu_gdn(1, f1);
        gdn64_cpu_quant(2, f1, ws + WS_Q2_OFF);
        ps_sum += now_s() - t;

        t = now_s();
        run_pl_layer(4u, p, &r);
        pl_sum += now_s() - t;

        float *f2 = (float *)(void *)(ws + WS_F2_OFF);
        t = now_s();
        gdn64_cpu_gdn(2, f2);
        gdn64_cpu_quant(3, f2, q3_buf);
        gdn64_opt_conv6(q3_buf, out);
        ps_sum += now_s() - t;

        total_sum += now_s() - t_all0;
    }

    const double ps_ms = ps_sum / iters * 1e3;
    const double pl_ms = pl_sum / iters * 1e3;
    const double total_ms = total_sum / iters * 1e3;

    double max_diff = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < ENC_OUT_SIZE; ++i) {
        double d = fabs((double)out[i] - (double)refout[i]);
        if (d > max_diff) max_diff = d;
        if (fabs((double)refout[i]) > max_ref) max_ref = fabs((double)refout[i]);
    }

    printf("image: %s\n", image);
    printf("runs: %d\n", iters);
    printf("PL time (conv2+conv4): %.3f ms\n", pl_ms);
    printf("PS time (rest stages): %.3f ms\n", ps_ms);
    printf("Total execution time : %.3f ms\n", total_ms);
    printf("split vs CPU reference: max|diff|=%.3e max_rel=%.3e\n",
           max_diff, max_diff / (max_ref > 0.0 ? max_ref : 1.0));

    /* Save raw latents and compressed packets (LC01 Rice / LC02 Laplace+CDF). */
    FILE *f = fopen("/tmp/latents.bin", "wb");
    if (f) {
        fwrite(out, sizeof(float), ENC_OUT_SIZE, f);
        fclose(f);
        printf("wrote /tmp/latents.bin (%u B)\n",
               (unsigned)(ENC_OUT_SIZE * sizeof(float)));
    }
    cin.latents = out;
    double t0 = now_s();
    pack_latents(&cin, &cpkt);
    double t1 = now_s();
    pack_latents_cdf(&cin, &cpkt_cdf);
    double t2 = now_s();
    const double pixels = (double)ENC_IN_SIZE / 3.0;
    const double raw_bytes = (double)ENC_IN_SIZE;
    if (cpkt.len > 0) {
        FILE *pf = fopen("/tmp/compressed_latents.bin", "wb");
        if (pf) { fwrite(cpkt.data, 1, cpkt.len, pf); fclose(pf); }
        printf("LC01 packet: %zu B (%.2f bpp, %.1f:1 vs raw), pack %.3f ms\n",
               cpkt.len, cpkt.len * 8.0 / pixels, raw_bytes / cpkt.len,
               (t1 - t0) * 1e3);
    } else {
        printf("LC01 packet: FAILED\n");
    }
    if (cpkt_cdf.len > 0) {
        FILE *pfc = fopen("/tmp/compressed_latents_cdf.bin", "wb");
        if (pfc) { fwrite(cpkt_cdf.data, 1, cpkt_cdf.len, pfc); fclose(pfc); }
        printf("LC02 packet: %zu B (%.2f bpp, %.1f:1 vs raw), pack %.3f ms\n",
               cpkt_cdf.len, cpkt_cdf.len * 8.0 / pixels, raw_bytes / cpkt_cdf.len,
               (t2 - t1) * 1e3);
    } else {
        printf("LC02 packet: FAILED\n");
    }
    if (cpkt.len > 0) {
        if (unpack_latents(&cpkt, &cout) != 0) {
            printf("LC01 unpack FAILED\n");
        } else {
            int bad = 0;
            for (size_t i = 0; i < ENC_OUT_SIZE; ++i)
                if (cout.q[i] != (int32_t)nearbyintf(out[i])) bad++;
            printf("LC01 unpack OK, mismatches = %d/%u\n", bad, ENC_OUT_SIZE);
        }
    }
    if (cpkt_cdf.len > 0) {
        if (unpack_latents_cdf(&cpkt_cdf, &cout_cdf) != 0) {
            printf("LC02 unpack FAILED\n");
        } else {
            int bad = 0;
            for (size_t i = 0; i < ENC_OUT_SIZE; ++i)
                if (cout_cdf.q[i] != (int32_t)nearbyintf(out[i])) bad++;
            printf("LC02 unpack OK, mismatches = %d/%u\n", bad, ENC_OUT_SIZE);
        }
    }

#if LOCOD_HW_BUILD
    deinit_locod();
#endif
    return 0;
}

#endif /* LOCOD_FPGA */

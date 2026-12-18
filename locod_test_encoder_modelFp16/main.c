/* ==========================================================================
 * main_optimization1.c  --  Priority 1: CPU-only baseline benchmark
 * ==========================================================================
 * Host-only driver for the PYNQ-Z2 ARM Cortex-A9 (no LoCod hardware calls,
 * no /dev/mem, no mmap). It compiles the same fp16 tiled encoder (`accel.c`)
 * with the normal ARM gcc and calls `forward(p, &r)` directly, timing it.
 *
 * Build on the board (in locod_test_encoder_modelFp16/):
 *   gcc -O2 -o run_cpu_opt1 main_optimization1.c accel.c \
 *       packet_codec.c packet_codec_cdf.c -lm
 *
 * Run:
 *   ./run_cpu_opt1                 # golden 64x64 vector
 *   ./run_cpu_opt1 image.png       # any stb_image format (resized to 64x64)
 *
 * Outputs (separate from locod-cpu so nothing is overwritten):
 *   /tmp/latents_cpu.bin
 *   /tmp/compressed_latents_cpu.bin       (Rice LC01)
 *   /tmp/compressed_latents_cdf_cpu.bin   (Laplace LC02)
 main_optimization1.c
 * ========================================================================== */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <math.h>

#include "io.h"
#include "locod_host.h"
#include "packet_codec.h"
#include "packet_codec_cdf.h"


#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

static long long ts_ns(struct timespec a, struct timespec b)
{
    return (long long)(b.tv_sec - a.tv_sec) * 1000000000LL
         + (long long)(b.tv_nsec - a.tv_nsec);
}

/* Decode an image and store as 3x64x64 float RGB in CHW order, /255. */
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

int main(int argc, char **argv)
{
    static unsigned char arena[PL_WS_OFFSET + WS_SIZE];
    static struct result_encoder r;
    static struct codec_in cin;
    static struct codec_packet cpkt, cpkt_cdf;
    static struct codec_out cout, cout_cdf;

    const double pixels = (double)ENC_IN_SIZE / 3.0;
    const double raw_bytes = (double)ENC_IN_SIZE;
    struct param_encoder *p = (struct param_encoder *) arena;
    struct timespec begin, end;

    memset(arena, 0, sizeof arena);

    if (argc > 1) {
        if (load_image_rgb64(argv[1], p->in) != 0)
            return 1;
    } else {
        for (size_t i = 0; i < ENC_IN_SIZE; ++i)
            p->in[i] = g_a_g_a_0_Conv_input_0[i];
    }

    p->w_off  = PL_W_OFFSET;
    p->ws_off = PL_WS_OFFSET;
    aidge_load_weights((fp16_t *) (arena + PL_W_OFFSET));

    /* Priority 1: call the encoder directly on the ARM CPU (no FPGA) */
    clock_gettime(CLOCK_MONOTONIC, &begin);
    forward(p, &r);
    clock_gettime(CLOCK_MONOTONIC, &end);
    long long fwd_ns = ts_ns(begin, end);

    printf("CPU-only forward() time : %.6f sec  (%.1f ms)\n",
           (double)fwd_ns / 1e9, (double)fwd_ns / 1e6);

    cin.latents = r.out;
    clock_gettime(CLOCK_MONOTONIC, &begin);
    pack_latents(&cin, &cpkt);
    clock_gettime(CLOCK_MONOTONIC, &end);
    long long rice_ns = ts_ns(begin, end);
    clock_gettime(CLOCK_MONOTONIC, &begin);
    pack_latents_cdf(&cin, &cpkt_cdf);
    clock_gettime(CLOCK_MONOTONIC, &end);
    long long cdf_ns = ts_ns(begin, end);

    printf("CPU pack Rice (LC01)   : %.3f ms  -> %zu B\n",
           (double)rice_ns / 1e6, cpkt.len);
    printf("CPU pack Laplace (LC02): %.3f ms  -> %zu B\n",
           (double)cdf_ns / 1e6, cpkt_cdf.len);
    printf("packet: %zu B (%.2f bpp, %.1f:1 vs raw)\n",
           cpkt.len, cpkt.len * 8.0 / pixels, raw_bytes / cpkt.len);
    if (cpkt_cdf.len > 0)
        printf("packet_cdf: %zu B (%.2f bpp, %.1f:1 vs raw, %.1f%% smaller)\n",
               cpkt_cdf.len, cpkt_cdf.len * 8.0 / pixels, raw_bytes / cpkt_cdf.len,
               cpkt.len ? 100.0 * (double)(cpkt.len - cpkt_cdf.len) / (double)cpkt.len : 0.0);

    if (unpack_latents(&cpkt, &cout) == 0 && unpack_latents_cdf(&cpkt_cdf, &cout_cdf) == 0)
        printf("unpack OK (both codecs), q[0] = %d\n", cout.q[0]);
    else
        printf("unpack FAILED\n");

    FILE *f = fopen("/tmp/latents_cpu.bin", "wb");
    if (f) { fwrite(r.out, sizeof(float), ENC_OUT_SIZE, f); fclose(f); }
    f = fopen("/tmp/compressed_latents_cpu.bin", "wb");
    if (f) { fwrite(cpkt.data, 1, cpkt.len, f); fclose(f); }
    f = fopen("/tmp/compressed_latents_cdf_cpu.bin", "wb");
    if (f) { fwrite(cpkt_cdf.data, 1, cpkt_cdf.len, f); fclose(f); }

    printf("wrote /tmp/latents_cpu.bin, /tmp/compressed_latents_cpu.bin, "
           "/tmp/compressed_latents_cdf_cpu.bin\n");
    return 0;
}

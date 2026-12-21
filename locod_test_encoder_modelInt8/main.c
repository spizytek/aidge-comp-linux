/* ==========================================================================
 * main.c  --  CPU driver for the LoCod INT8 encoder-model test
 * ==========================================================================
 * This file MUST be the FIRST argument after -f in locod.sh.
 * Keep the accelerator calls on single lines with bare integer literals;
 * locod.sh greps this file's raw text.
 * Everything that cannot be synthesized is inside #ifndef LOCOD_FPGA.
 * ========================================================================== */

#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <math.h>

#include "io.h"

#ifndef LOCOD_FPGA
#  if defined(__has_include) && __has_include("locod.h")
#    include "locod.h"
#    define LOCOD_HW_BUILD 1
#  else
#    include "locod_host.h"
#    define LOCOD_HW_BUILD 0
#  endif
#  include "packet_codec.h"
#  include "packet_codec_cdf.h"
#  define STB_IMAGE_IMPLEMENTATION
#  include "stb_image.h"
#endif

#ifndef LOCOD_FPGA

/* Load an image as 3x128x128 float RGB in CHW order, /255. */
static int load_image_rgb128(const char *path, float *dst)
{
    int w, h, n;
    unsigned char *rgb = stbi_load(path, &w, &h, &n, 3);
    if (!rgb) {
        fprintf(stderr, "stb_image: cannot load '%s': %s\n",
                path, stbi_failure_reason());
        return -1;
    }
    for (int y = 0; y < 128; ++y) {
        float fy = ((float)y + 0.5f) * (float)h / 128.0f - 0.5f;
        int y0 = (int)floorf(fy);
        float ty = fy - (float)y0;
        int y1 = y0 + 1;
        if (y0 < 0) y0 = 0;
        if (y0 > h - 1) y0 = h - 1;
        if (y1 < 0) y1 = 0;
        if (y1 > h - 1) y1 = h - 1;
        for (int x = 0; x < 128; ++x) {
            float fx = ((float)x + 0.5f) * (float)w / 128.0f - 0.5f;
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
                dst[((size_t)c * 128 + (size_t)y) * 128 + (size_t)x] = v / 255.0f;
            }
        }
    }
    stbi_image_free(rgb);
    return 0;
}

int main(int argc, char **argv)
{
    static struct param_encoder p;
    static struct result_encoder r;
    static struct codec_in cin;
    static struct codec_packet cpkt;
    static struct codec_packet cpkt_cdf;
    static struct codec_out cout;
    static struct codec_out cout_cdf;
    static float packed[ENC_OUT_SIZE];
    struct timespec begin_fpga, end_fpga, begin_cpu, end_cpu, begin_cdf, end_cdf;
    const double pixels = (double)ENC_IN_SIZE / 3.0;   /* 16384 = 128*128 */
    const double raw_bytes = (double)ENC_IN_SIZE;      /* 49152 RGB bytes  */

    if (argc < 2) {
        fprintf(stderr, "usage: %s <image.png|jpg|bmp>\n", argv[0]);
        return 1;
    }
    if (load_image_rgb128(argv[1], p.in) != 0) {
        perror("load image error");
        return 1;
    }

    init_locod(1);
    for (size_t i = 0; i < ENC_OUT_SIZE; ++i)
        r.out[i] = 0.0f;

    clock_gettime(CLOCK_MONOTONIC, &begin_fpga);
    FPGA(forward, &p, &r, 0);
    wait_accelerator(&r, 0);
    clock_gettime(CLOCK_MONOTONIC, &end_fpga);
    deinit_locod();

    /* Packet codecs round float latents to integers.  Model A's latent lies
     * on the grid y = q * ENC_LATENT_SCALE, so pack q = y / scale to keep it
     * lossless; the ground station multiplies back by ENC_LATENT_SCALE. */
    for (size_t i = 0; i < ENC_OUT_SIZE; ++i)
        packed[i] = r.out[i] / ENC_LATENT_SCALE;
    cin.latents = packed;
    clock_gettime(CLOCK_MONOTONIC, &begin_cpu);
    CPU(pack_latents, &cin, &cpkt);
    clock_gettime(CLOCK_MONOTONIC, &end_cpu);
    clock_gettime(CLOCK_MONOTONIC, &begin_cdf);
    CPU(pack_latents_cdf, &cin, &cpkt_cdf);
    clock_gettime(CLOCK_MONOTONIC, &end_cdf);

    printf("latents[0..7]:");
    for (int i = 0; i < 8; ++i)
        printf(" %.6f", r.out[i]);
    printf("\n");

    FILE *f = fopen("/tmp/latents.bin", "wb");
    if (f) {
        fwrite(r.out, sizeof(float), ENC_OUT_SIZE, f);
        fclose(f);
        printf("wrote /tmp/latents.bin (%zu B)\n", (size_t)ENC_OUT_SIZE * sizeof(float));
    }
    FILE *pf = fopen("/tmp/compressed_latents.bin", "wb");
    if (pf) { fwrite(cpkt.data, 1, cpkt.len, pf); fclose(pf);
        printf("wrote /tmp/compressed_latents.bin (%zu B)\n", cpkt.len); }
    FILE *pfc = fopen("/tmp/compressed_latents_cdf.bin", "wb");
    if (pfc) { fwrite(cpkt_cdf.data, 1, cpkt_cdf.len, pfc); fclose(pfc);
        printf("wrote /tmp/compressed_latents_cdf.bin (%zu B)\n", cpkt_cdf.len); }

    if (cpkt.len > 0)
        printf("LC01 packet: %zu B (%.2f bpp, %.1f:1 vs raw)\n",
               cpkt.len, cpkt.len * 8.0 / pixels, raw_bytes / cpkt.len);
    else
        printf("LC01 packet: FAILED (buffer overflow or error)\n");
    if (cpkt_cdf.len > 0)
        printf("LC02 packet: %zu B (%.2f bpp, %.1f:1 vs raw)\n",
               cpkt_cdf.len, cpkt_cdf.len * 8.0 / pixels, raw_bytes / cpkt_cdf.len);
    else
        printf("LC02 packet: FAILED (buffer overflow or error)\n");

    if (unpack_latents(&cpkt, &cout) != 0)
        printf("LC01 unpack FAILED\n");
    else {
        int bad = 0;
        for (size_t i = 0; i < ENC_OUT_SIZE; ++i)
            if (cout.q[i] != (int32_t)nearbyintf(packed[i])) bad++;
        printf("LC01 unpack OK, mismatches = %d/%d\n", bad, ENC_OUT_SIZE);
    }
    if (cpkt_cdf.len > 0) {
        if (unpack_latents_cdf(&cpkt_cdf, &cout_cdf) != 0)
            printf("LC02 unpack FAILED\n");
        else {
            int bad = 0;
            for (size_t i = 0; i < ENC_OUT_SIZE; ++i)
                if (cout_cdf.q[i] != (int32_t)nearbyintf(packed[i])) bad++;
            printf("LC02 unpack OK, mismatches = %d/%d\n", bad, ENC_OUT_SIZE);
        }
    }

    printf("CPU pack LC01 : %.3f ms\n", (double)(end_cpu.tv_sec - begin_cpu.tv_sec) * 1e3 +
           (double)(end_cpu.tv_nsec - begin_cpu.tv_nsec) / 1e6);
    printf("CPU pack LC02 : %.3f ms\n", (double)(end_cdf.tv_sec - begin_cdf.tv_sec) * 1e3 +
           (double)(end_cdf.tv_nsec - begin_cdf.tv_nsec) / 1e6);
    printf("FPGA execution time : %f sec\n",
           (double)(end_fpga.tv_nsec - begin_fpga.tv_nsec) / 1000000000.0 +
           (double)(end_fpga.tv_sec - begin_fpga.tv_sec));
    return 0;
}

#endif /* LOCOD_FPGA */

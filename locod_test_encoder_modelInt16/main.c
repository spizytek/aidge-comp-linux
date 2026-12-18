/* ==========================================================================
 * main.c  --  CPU driver for the LoCod encoder-model test
 * ==========================================================================
 * This file MUST be the FIRST argument after -f in locod.sh.
 * Reason: locod.sh sets  MAIN_FILE="${FILES[0]}"  and only scans that one
 * file for the init_locod and FPGA calls. Anything in the other three files
 * is invisible to the accelerator generator.
 *
 * Two hard rules, both enforced by grep in locod.sh, not by a C parser:
 *
 *   1. The init_locod argument must be a bare integer literal.
 *   2. Each FPGA call must sit on ONE line with a literal accelerator index.
 *
 *   - Wrapping either call across lines  -> accelerator silently missing
 *   - Using #define or a variable         -> garbage in locod_top.vhd
 *
 * WARNING: do not write the call syntax in comments or #if 0 blocks.
 * locod.sh greps the raw text of this file, so a commented-out example is
 * counted as a real accelerator. Keep the words "FPGA" and "init_locod"
 * separated from their "(" here.
 *
 * Everything that cannot be synthesized is inside #ifndef LOCOD_FPGA,
 * because Panda-Bambu compiles THIS file too (with -DLOCOD_FPGA).
 * ========================================================================== */

#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <math.h>

#include "io.h"



#ifndef LOCOD_FPGA
/* Inside a locod.sh build, locod.h is copied into the flat build directory
 * and is picked up here -> the real hardware API.
 * On a plain desktop build it does not exist, so we fall back to the
 * software shim and this becomes an ordinary CPU program. */
#  if defined(__has_include) && __has_include("locod.h")
#    include "locod.h"
#    define LOCOD_HW_BUILD 1
#  else
#    include "locod_host.h"
#    define LOCOD_HW_BUILD 0
#  endif

#    include "packet_codec.h"
#    include "packet_codec_cdf.h"
#    define STB_IMAGE_IMPLEMENTATION
#    include "stb_image.h"

#endif



#if LOCOD_HW_BUILD
/* The weights and the activation workspace live at fixed offsets after the
 * struct inside the PL-visible DDR window (see PL_W_OFFSET / PL_WS_OFFSET in
 * io.h), so the hardware can stream them over AXI. Those offsets place them
 * past the param/result buffers that locod-core maps at DMA_BASE_ADDR
 * (= 0x10000000 on PYNQ-Z2). */
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <unistd.h>

#  ifndef DMA_BASE_ADDR
#    define DMA_BASE_ADDR 0x1E000000u
#  endif
#endif

#ifndef LOCOD_FPGA


static long long ts_ns(struct timespec a, struct timespec b)
{
    return (long long)(b.tv_sec - a.tv_sec) * 1000000000LL
         + (long long)(b.tv_nsec - a.tv_nsec);
}



#ifndef LOCOD_FPGA
/* Decode any stb_image-supported file (PNG/JPEG/BMP) and store it as
 * 3x64x64 float RGB in CHW order, /255, matching the model input layout.
 * Images already 64x64 are copied exactly; other sizes are bilinearly resized. */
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
#endif

int main(int argc, char **argv)
{
    static struct codec_in     cin;
    static struct codec_packet cpkt;
    static struct codec_packet cpkt_cdf;
    static struct codec_out    cout;
    static struct codec_out    cout_cdf;


    static struct result_encoder r;
    const double pixels   = (double)ENC_IN_SIZE / 3.0;      /* 4096 = 64*64   */
    const double raw_bytes = (double)ENC_IN_SIZE;           /* 12288          */


    /* The fp16 weights are ~7.01 MB and the workspace 3.13 MB. On the board
     * the driver copies the struct to DMA_BASE_ADDR and the two buffers are
     * mapped separately at DMA_BASE_ADDR + PL_*_OFFSET. On the desktop we
     * mirror that layout with one contiguous arena: struct at 0, weight blob
     * at PL_W_OFFSET, workspace at PL_WS_OFFSET. */
#if LOCOD_HW_BUILD
    static struct param_encoder p_store;
    struct param_encoder *p = &p_store;
#else
    static unsigned char arena[PL_WS_OFFSET + WS_SIZE];
    struct param_encoder *p = (struct param_encoder *) arena;
    memset(arena, 0, sizeof arena);     /* struct + workspace, before use  */
#endif

    struct timespec begin_fpga, end_fpga, begin_cpu, end_cpu, begin_cdf, end_cdf;	/* Clock timespecs */


    /* Input image: argv[1] if given (any stb_image format), else the golden
     * test vector (identical to reference bin/run_export). */
    if (argc > 1) {
        if (load_image_rgb64(argv[1], p->in) != 0)
            { perror("load image error"); return 1; }
    } else {
        for (size_t i = 0; i < ENC_IN_SIZE; ++i)
            p->in[i] = g_a_g_a_0_Conv_input_0[i];
    }

    /* Tell the accelerator where the buffers are (relative to the struct) */
    p->w_off  = PL_W_OFFSET;
    p->ws_off = PL_WS_OFFSET;

#if LOCOD_HW_BUILD
    {
        int fd = open("/dev/mem", O_RDWR | O_SYNC);
        if (fd < 0) { perror("open /dev/mem"); return 1; }

        int16_t *wmap = mmap(NULL, (size_t) W_BLOB_BYTES,
                            PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                            DMA_BASE_ADDR + PL_W_OFFSET);
        unsigned char *wsmap = mmap(NULL, WS_SIZE, PROT_READ | PROT_WRITE,
                                    MAP_SHARED, fd,
                                    DMA_BASE_ADDR + PL_WS_OFFSET);
        if (wmap == MAP_FAILED || wsmap == MAP_FAILED) {
            perror("mmap PL buffers"); close(fd); return 1;
        }

        memset(wsmap, 0, WS_SIZE);      /* same zero-init as the old static */
        aidge_load_weights(wmap);       /* 7.02 MB int16 weights+metadata         */

        close(fd);                      /* mappings stay valid             */
    }
#else
    aidge_load_weights((int16_t *) (arena + PL_W_OFFSET));
#endif

    /* One hardware accelerator will be instantiated at index 0 */
    init_locod(1);

    /* Fire-and-forget: copies param+result into accelerator memory and
     * starts accel 0. Does NOT block, does NOT return anything. */
    //test 
    for (size_t i = 0; i < ENC_OUT_SIZE; ++i) r.out[i] = 42.0f;   /* before FPGA(forward, &p, &r, 0); */
    printf("before[0]=%f\n", r.out[0]);      // must print 42.0
    clock_gettime(CLOCK_MONOTONIC, &begin_fpga);
    FPGA(forward, p, &r, 0);

    /* Results are only valid after this returns */
    wait_accelerator(&r, 0);
    clock_gettime(CLOCK_MONOTONIC, &end_fpga);
    printf("after[0]=%f\n", r.out[0]);       // 0.0 ⇒ accelerator wrote zeros
    
    //THe CPU code 
    cin.latents = r.out;   
    clock_gettime(CLOCK_MONOTONIC, &begin_cpu);
    CPU(pack_latents, &cin, &cpkt);                 /* Rice codec (LC01) */
    clock_gettime(CLOCK_MONOTONIC, &end_cpu);
    clock_gettime(CLOCK_MONOTONIC, &begin_cdf);
    CPU(pack_latents_cdf, &cin, &cpkt_cdf);         /* Laplace + range coder (LC02) */
    clock_gettime(CLOCK_MONOTONIC, &end_cdf);



    //So that we can save the latents
    FILE *f = fopen("/tmp/latents.bin", "wb");      /* before the print loop */
    FILE *pf = fopen("/tmp/compressed_latents.bin", "wb");
    FILE *pfc = fopen("/tmp/compressed_latents_cdf.bin", "wb");
    
    /* Same format as the reference executable, so the two outputs can be
     * diffed directly:  ./bin/run_export vs ./locod-cpu */
    // for (size_t i = 0; i < ENC_OUT_SIZE; ++i)
    //     printf("%.10f ", r.out[i]);
    // printf("\n");

    if (f) {
        fwrite(r.out, sizeof(float), ENC_OUT_SIZE, f);   /* one write, 20,480 B   */
        fclose(f);
    }


    if (pf) {
        fwrite(cpkt.data, 1, cpkt.len, pf);
        fclose(pf);
        printf("wrote /tmp/compressed_latents.bin (%zu B)\n", cpkt.len);
    }
    if (pfc) {
        fwrite(cpkt_cdf.data, 1, cpkt_cdf.len, pfc);
        fclose(pfc);
        printf("wrote /tmp/compressed_latents_cdf.bin (%zu B)\n", cpkt_cdf.len);
    }

    deinit_locod();

        /* Print execution time */
    printf("FPGA execution time : %f sec\n",
        (double)(end_fpga.tv_nsec-begin_fpga.tv_nsec)/1000000000 + (double)(end_fpga.tv_sec-begin_fpga.tv_sec));

    // printf("CPU execution time : %f sec\n",
    //     (double)(begin_cpu.tv_nsec-begin_cpu.tv_nsec)/1000000000 + (double)(end_cpu.tv_sec-end_cpu.tv_sec));
    
    long long cpu_ns = ts_ns(begin_cpu, end_cpu);
    long long cdf_ns = ts_ns(begin_cdf, end_cdf);
    printf("CPU execution time : %lld ns  (%.3f ms)\n", cpu_ns, cpu_ns / 1e6);
    printf("CPU execution time (CDF) : %lld ns  (%.3f ms)\n", cdf_ns, cdf_ns / 1e6);



    printf("packet: %zu B  (%.2f bpp, %.1f:1 vs raw)\n", cpkt.len, cpkt.len * 8.0 / pixels, raw_bytes / cpkt.len);
    if (cpkt_cdf.len > 0)
        printf("packet_cdf: %zu B  (%.2f bpp, %.1f:1 vs raw, %.1f%% smaller)\n",
               cpkt_cdf.len, cpkt_cdf.len * 8.0 / pixels, raw_bytes / cpkt_cdf.len,
               cpkt.len ? 100.0 * (double)(cpkt.len - cpkt_cdf.len) / (double)cpkt.len : 0.0);
    else
        printf("packet_cdf: FAILED (buffer overflow or error)\n");
    
    
    /* local sanity check: decode both packets */
    if (unpack_latents(&cpkt, &cout) != 0)
        printf("unpack FAILED\n");
    else
        printf("unpack OK, q[0] = %d (vs round(y[0]) = %d)\n",
               cout.q[0], (int)nearbyintf(r.out[0]));

    if (cpkt_cdf.len > 0) {
        if (unpack_latents_cdf(&cpkt_cdf, &cout_cdf) != 0)
            printf("unpack_cdf FAILED\n");
        else
            printf("unpack_cdf OK, q[0] = %d (vs round(y[0]) = %d)\n",
                   cout_cdf.q[0], (int)nearbyintf(r.out[0]));
    }

    return 0;
}

#endif /* LOCOD_FPGA */

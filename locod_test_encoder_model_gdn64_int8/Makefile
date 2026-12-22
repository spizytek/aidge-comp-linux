# Desktop build + profiler for the GDN64 INT8 encoder reference.
#
#   make            -> bin/run_encoder
#   ./bin/run_encoder [image.png] [iters]
#   make clean
CC       ?= gcc
CFLAGS   ?= -O3 -Wall -Wextra -funroll-loops
LDLIBS   := -lm

TARGET   := bin/run_encoder
OBJDIR   := build
OBJS     := $(OBJDIR)/main.o $(OBJDIR)/g_a_gdn64_int8.o $(OBJDIR)/accel.o $(OBJDIR)/kernel_cpu_gdn64.o $(OBJDIR)/packet_codec.o $(OBJDIR)/packet_codec_cdf.o

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS) | bin
	$(CC) $(OBJS) $(LDLIBS) -o $@

$(OBJDIR)/main.o: main.c io.h g_a_gdn64_int8.h locod_host.h packet_codec.h packet_codec_cdf.h stb_image.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/g_a_gdn64_int8.o: g_a_gdn64_int8.c g_a_gdn64_int8.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/accel.o: accel.c io.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/kernel_cpu_gdn64.o: kernel_cpu_gdn64.c io.h params_gdn64_pl.h params_gdn64_cpu.h g_a_gdn64_int8.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/packet_codec.o: packet_codec.c packet_codec.h io.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/packet_codec_cdf.o: packet_codec_cdf.c packet_codec_cdf.h packet_codec.h io.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR) bin:
	mkdir -p $@

clean:
	rm -rf $(OBJDIR) bin

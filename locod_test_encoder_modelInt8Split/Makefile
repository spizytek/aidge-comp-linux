# Desktop build of the int8 spatial split encoder (CPU reference kernel).
#
#   make            -> bin/run_encoder
#   ./bin/run_encoder [image.png]
#   make clean
CC       ?= gcc
CFLAGS   ?= -O3 -Wall -Wextra
LDLIBS   := -lm -lpthread

TARGET   := bin/run_encoder
OBJDIR   := build
OBJS     := $(OBJDIR)/main.o $(OBJDIR)/kernel_cpu.o $(OBJDIR)/accel.o $(OBJDIR)/packet_codec.o $(OBJDIR)/packet_codec_cdf.o

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS) | bin
	$(CC) $(OBJS) $(LDLIBS) -o $@

$(OBJDIR)/main.o: main.c io.h stb_image.h packet_codec.h packet_codec_cdf.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/kernel_cpu.o: kernel_cpu.c io.h params_int8.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/accel.o: accel.c io.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/packet_codec.o: packet_codec.c packet_codec.h io.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/packet_codec_cdf.o: packet_codec_cdf.c packet_codec_cdf.h packet_codec.h io.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR) bin:
	mkdir -p $@

clean:
	rm -rf $(OBJDIR) bin

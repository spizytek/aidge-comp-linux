# Desktop build of the LoCod INT8 encoder-model test.
#
#   make            -> bin/run_encoder
#   ./bin/run_encoder [image]
#   make clean
#
# This does NOT replace locod.sh. The board build is still produced by:
#
#   cd ../LoCod
#   bash ./locod.sh -t pynqz2 --no-hard \
#     -f ../locod_test_encoder_modelInt8/main.c \
#        ../locod_test_encoder_modelInt8/accel.c \
#        ../locod_test_encoder_modelInt8/io.h \
#        ../locod_test_encoder_modelInt8/g_a_int8.c \
#        ../locod_test_encoder_modelInt8/g_a_int8.h \
##        ../locod_test_encoder_modelInt8/stb_image.h

CC       ?= gcc
CFLAGS   ?= -O2 -Wall -Wextra
LDLIBS   := -lm

TARGET   := bin/run_encoder
OBJDIR   := build
OBJS     := $(OBJDIR)/main.o $(OBJDIR)/accel.o $(OBJDIR)/g_a_int8.o $(OBJDIR)/packet_codec.o $(OBJDIR)/packet_codec_cdf.o

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS) | bin
	$(CC) $(OBJS) $(LDLIBS) -o $@

$(OBJDIR)/main.o: main.c io.h locod_host.h stb_image.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/accel.o: accel.c io.h g_a_int8.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/g_a_int8.o: g_a_int8.c g_a_int8.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/packet_codec.o: packet_codec.c packet_codec.h io.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/packet_codec_cdf.o: packet_codec_cdf.c packet_codec_cdf.h packet_codec.h io.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR) bin:
	mkdir -p $@

clean:
	rm -rf $(OBJDIR) bin

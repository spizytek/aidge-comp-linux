# Desktop build of the LoCod encoder-model test (INT16).
#
#   make            -> bin/run_encoder
#   ./bin/run_encoder
#   make clean
#
# This does NOT replace locod.sh. It only lets you check the model on your
# laptop. The cross-compiled / board executable is still produced by:
#
#   cd ../LoCod
#   bash ./locod.sh -t pynqz2 --no-hard \
#     -f ../locod_test_encoder_modelInt16/main.c \
#        ../locod_test_encoder_modelInt16/accel.c \
#        ../locod_test_encoder_modelInt16/io.h \
#        ../locod_test_encoder_modelInt16/params_int16.h \
#        ../locod_test_encoder_modelInt16/packet_codec.c \
#        ../locod_test_encoder_modelInt16/packet_codec.h \
#        ../locod_test_encoder_modelInt16/packet_codec_cdf.c \
#        ../locod_test_encoder_modelInt16/packet_codec_cdf.h \
#        ../locod_test_encoder_modelInt16/stb_image.h

CC       ?= gcc
CFLAGS   ?= -O2 -Wall -Wextra
LDLIBS   := -lm

TARGET   := bin/run_encoder
OBJDIR   := build
OBJS     := $(OBJDIR)/main.o $(OBJDIR)/accel.o $(OBJDIR)/packet_codec.o $(OBJDIR)/packet_codec_cdf.o

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS) | bin
	$(CC) $(OBJS) $(LDLIBS) -o $@

$(OBJDIR)/main.o: main.c io.h locod_host.h stb_image.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/accel.o: accel.c io.h params_int16.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/packet_codec.o: packet_codec.c packet_codec.h io.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/packet_codec_cdf.o: packet_codec_cdf.c packet_codec_cdf.h packet_codec.h io.h | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR) bin:
	mkdir -p $@

clean:
	rm -rf $(OBJDIR) bin

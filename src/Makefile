# latent-ledger: neuralese harness + signed latent-message tools
#   make                      # uses ~/src/llama.cpp
#   make LLAMA=/path/to/llama.cpp
#   make test                 # unit tests (no model, no llama.cpp needed)
#   make test-asan            # the same under AddressSanitizer + UBSan
LLAMA   ?= $(HOME)/src/llama.cpp
CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -std=c11
LLAMA_CPP = -I$(LLAMA)/include -I$(LLAMA)/ggml/include
LLAMA_LD  = -L$(LLAMA)/build/bin -Wl,-rpath,$(LLAMA)/build/bin -lllama -lggml -lggml-base -lm

# vendored crypto (see vendor/VERSIONS.txt): Ed25519 from Monocypher, BLAKE3 portable+SSE2+SSE4.1
V        = vendor
CRYPTO_CPP = -I$(V)/monocypher -I$(V)/blake3 -DBLAKE3_NO_AVX2 -DBLAKE3_NO_AVX512
CRYPTO_OBJ = build/monocypher.o build/monocypher-ed25519.o build/blake3.o build/blake3_dispatch.o \
             build/blake3_portable.o build/blake3_sse2.o build/blake3_sse41.o build/nl_tx.o
CORE_OBJ = $(CRYPTO_OBJ) build/nl_kv.o build/nl_shm.o

TOOLS = neuralese nl_dump nl_cmp nl_keygen nl_send nl_verify nl_audit nl_recv nl_ringbench nl_calib nl_inspect
all: $(TOOLS)

build:
	mkdir -p build
build/monocypher.o: $(V)/monocypher/monocypher.c | build
	$(CC) -O2 -std=c11 $(CRYPTO_CPP) -c -o $@ $<
build/monocypher-ed25519.o: $(V)/monocypher/monocypher-ed25519.c | build
	$(CC) -O2 -std=c11 $(CRYPTO_CPP) -c -o $@ $<
build/blake3.o: $(V)/blake3/blake3.c | build
	$(CC) -O2 -std=c11 $(CRYPTO_CPP) -c -o $@ $<
build/blake3_dispatch.o: $(V)/blake3/blake3_dispatch.c | build
	$(CC) -O2 -std=c11 $(CRYPTO_CPP) -c -o $@ $<
build/blake3_portable.o: $(V)/blake3/blake3_portable.c | build
	$(CC) -O2 -std=c11 $(CRYPTO_CPP) -c -o $@ $<
build/blake3_sse2.o: $(V)/blake3/blake3_sse2.c | build
	$(CC) -O2 -std=c11 -msse2 $(CRYPTO_CPP) -c -o $@ $<
build/blake3_sse41.o: $(V)/blake3/blake3_sse41.c | build
	$(CC) -O2 -std=c11 -msse4.1 $(CRYPTO_CPP) -c -o $@ $<
build/nl_tx.o: nl_tx.c nl_tx.h | build
	$(CC) $(CFLAGS) $(CRYPTO_CPP) -c -o $@ $<
build/nl_kv.o: nl_kv.c nl_kv.h | build
	$(CC) $(CFLAGS) -c -o $@ $<
build/nl_shm.o: nl_shm.c nl_shm.h | build
	$(CC) $(CFLAGS) -c -o $@ $<

HARNESS = neuralese.c neuralese_msg.h
neuralese: $(HARNESS)
	$(CC) $(LLAMA_CPP) $(CFLAGS) -o $@ neuralese.c $(LLAMA_LD)
nl_dump: nl_dump.c nl_drift.h $(HARNESS)
	$(CC) $(LLAMA_CPP) $(CFLAGS) -o $@ nl_dump.c $(LLAMA_LD)
nl_cmp: nl_cmp.c nl_drift.h
	$(CC) $(CFLAGS) -o $@ nl_cmp.c -lm
nl_keygen: nl_keygen.c $(CRYPTO_OBJ)
	$(CC) $(CFLAGS) $(CRYPTO_CPP) -o $@ nl_keygen.c $(CRYPTO_OBJ)
nl_verify: nl_verify.c $(CRYPTO_OBJ)
	$(CC) $(CFLAGS) $(CRYPTO_CPP) -o $@ nl_verify.c $(CRYPTO_OBJ)
COMMON = nl_common.h nl_kv.h nl_shm.h $(HARNESS) $(CORE_OBJ)
nl_send: nl_send.c nl_batch.h $(COMMON)
	$(CC) $(LLAMA_CPP) $(CRYPTO_CPP) $(CFLAGS) -o $@ nl_send.c $(CORE_OBJ) $(LLAMA_LD)
nl_audit: nl_audit.c nl_batch.h $(COMMON)
	$(CC) $(LLAMA_CPP) $(CRYPTO_CPP) $(CFLAGS) -o $@ nl_audit.c $(CORE_OBJ) $(LLAMA_LD)
nl_recv: nl_recv.c $(COMMON)
	$(CC) $(LLAMA_CPP) $(CRYPTO_CPP) $(CFLAGS) -o $@ nl_recv.c $(CORE_OBJ) $(LLAMA_LD)
nl_calib: nl_calib.c
	$(CC) $(CFLAGS) -o $@ nl_calib.c -lm
nl_inspect: nl_inspect.c $(COMMON)
	$(CC) $(LLAMA_CPP) $(CRYPTO_CPP) $(CFLAGS) -o $@ nl_inspect.c $(CORE_OBJ) $(LLAMA_LD) -pthread
nl_ringbench: nl_ringbench.c nl_shm.h $(CORE_OBJ)
	$(CC) $(CRYPTO_CPP) $(CFLAGS) -o $@ nl_ringbench.c $(CORE_OBJ) -lm

# unit tests: pure C, no llama.cpp
test_nl: test_nl.c nl_kv.h nl_shm.h nl_tx.h $(CORE_OBJ)
	$(CC) $(CRYPTO_CPP) $(CFLAGS) -o $@ test_nl.c $(CORE_OBJ) -lm
test: test_nl
	./test_nl
SAN = -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
test-asan:
	mkdir -p build/asan
	$(CC) $(SAN) -std=c11 -Wall -Wextra $(CRYPTO_CPP) -DBLAKE3_NO_SSE2 -DBLAKE3_NO_SSE41 -o build/asan/test_nl test_nl.c nl_tx.c nl_kv.c nl_shm.c \
	  $(V)/monocypher/monocypher.c $(V)/monocypher/monocypher-ed25519.c $(V)/blake3/blake3.c \
	  $(V)/blake3/blake3_dispatch.c $(V)/blake3/blake3_portable.c -lm
	ASAN_OPTIONS=detect_leaks=1:handle_segv=0 UBSAN_OPTIONS=halt_on_error=1 ./build/asan/test_nl

data/gsm8k_test.jsonl:
	mkdir -p data
	curl -L -o $@ https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
data: data/gsm8k_test.jsonl

clean:
	rm -rf build $(TOOLS) test_nl

.PHONY: all data clean test test-asan

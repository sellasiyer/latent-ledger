# latent-ledger: neuralese harness + signed latent-message tools
#   make                      # uses ~/src/llama.cpp
#   make LLAMA=/path/to/llama.cpp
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

TOOLS = neuralese nl_dump nl_cmp nl_keygen nl_send nl_verify nl_audit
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
nl_send: nl_send.c nl_common.h $(HARNESS) $(CRYPTO_OBJ)
	$(CC) $(LLAMA_CPP) $(CRYPTO_CPP) $(CFLAGS) -o $@ nl_send.c $(CRYPTO_OBJ) $(LLAMA_LD)
nl_audit: nl_audit.c nl_common.h $(HARNESS) $(CRYPTO_OBJ)
	$(CC) $(LLAMA_CPP) $(CRYPTO_CPP) $(CFLAGS) -o $@ nl_audit.c $(CRYPTO_OBJ) $(LLAMA_LD)

data/gsm8k_test.jsonl:
	mkdir -p data
	curl -L -o $@ https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
data: data/gsm8k_test.jsonl

clean:
	rm -rf build $(TOOLS)

.PHONY: all data clean

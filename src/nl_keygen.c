/* nl_keygen.c: create an agent identity (Ed25519). The key file holds the 32-byte seed, mode 0600. */
#include "nl_tx.h"
#include <stdio.h>

int main(int argc, char ** argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s agent.key\n", argv[0]); return 1; }
    nl_key_t k;
    int r = nl_key_generate(argv[1], &k);
    if (r == -2) { fprintf(stderr, "error: %s already exists (refusing to overwrite a key)\n", argv[1]); return 1; }
    if (r != 0)  { fprintf(stderr, "error: could not create %s\n", argv[1]); return 1; }
    char hx[65]; nl_hex(k.pk, 32, hx);
    printf("%s  agent id (public key): %s\n", argv[1], hx);
    return 0;
}

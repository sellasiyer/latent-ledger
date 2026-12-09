/* nl_verify.c: transport-tier verification of a ledger. No model needed.
 *   - structure (magic, version, section sizes; v2 and v3 messages)
 *   - section hashes and Ed25519 signature
 *   - per-sender chain: seq increments by 1, prev_id = id of that sender's previous message
 *   - optional: --expect-key agent.key  (sender must be this identity)
 * Exit code 0 only if every record passes.
 */
#include "nl_tx.h"
#include <stdlib.h>
#include <string.h>

int main(int argc, char ** argv) {
    const char * path = NULL, * expect = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--expect-key") && i + 1 < argc) expect = argv[++i];
        else if (!strcmp(argv[i], "--ledger") && i + 1 < argc) path = argv[++i];
        else path = argv[i];
    }
    if (!path) { fprintf(stderr, "usage: %s [--ledger] ledger [--expect-key agent.key]\n", argv[0]); return 1; }
    nl_chain_t chain; memset(&chain, 0, sizeof chain);
    uint8_t want[32];
    if (expect) { nl_key_t k; if (nl_key_load(expect, &k)) { fprintf(stderr, "cannot load %s\n", expect); return 1; } memcpy(want, k.pk, 32); chain.expect_pk = want; }

    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 1; }
    int n = 0, bad = 0;
    size_t len; const char * err = NULL; uint8_t * buf;

    while ((buf = nl_ledger_next(f, &len, &err))) {
        nl_tx_view_t v; const char * why = NULL;
        char idhex[65] = "-", ahex[65] = "-";
        if (nl_tx_parse(buf, len, &v, &why) == 0 && nl_tx_verify(&v, &why) == 0) {
            uint8_t id[32]; nl_tx_id(v.hdr, id); nl_hex(id, 32, idhex); nl_hex(v.hdr->agent_id, 32, ahex);
            why = nl_chain_check(&chain, v.hdr, id);
            printf("#%-3d %s  v%u agent %.12s  seq %-4llu id %.16s  %s%s%s\n", n, why ? "FAIL" : "ok  ", v.hdr->version, ahex,
                   (unsigned long long) v.hdr->seq, idhex, why ? why : "",
                   (!why && v.hdr->version >= 3) ? "backend: " : "", (!why && v.hdr->version >= 3) ? v.hdr->backend_desc : "");
        } else {
            printf("#%-3d FAIL  %s\n", n, why ? why : "unparseable");
        }
        if (why) bad++;
        n++; free(buf);
    }
    if (err) { printf("ledger error after record %d: %s\n", n, err); bad++; }
    fclose(f);
    printf("\n%d messages, %d failed, %d agent(s)  ->  %s\n", n, bad, chain.n_ag, bad ? "TRANSPORT FAIL" : "TRANSPORT OK");
    return bad ? 2 : 0;
}

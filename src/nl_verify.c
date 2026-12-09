/* nl_verify.c: transport-tier verification of a ledger. No model needed.
 *   - structure (magic, version, section sizes)
 *   - section hashes and Ed25519 signature
 *   - per-sender chain: seq increments by 1, prev_id = id of that sender's previous message
 *   - optional: --expect-key agent.key  (sender must be this identity)
 * Exit code 0 only if every record passes.
 */
#include "nl_tx.h"
#include <stdlib.h>
#include <string.h>

#define MAX_AGENTS 64

int main(int argc, char ** argv) {
    const char * path = NULL, * expect = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--expect-key") && i + 1 < argc) expect = argv[++i];
        else path = argv[i];
    }
    if (!path) { fprintf(stderr, "usage: %s ledger [--expect-key agent.key]\n", argv[0]); return 1; }
    uint8_t want[32]; bool have_want = false;
    if (expect) { nl_key_t k; if (nl_key_load(expect, &k)) { fprintf(stderr, "cannot load %s\n", expect); return 1; } memcpy(want, k.pk, 32); have_want = true; }

    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 1; }
    struct { uint8_t agent[32], last_id[32]; uint64_t next_seq; } ag[MAX_AGENTS];
    int n_ag = 0, n = 0, bad = 0;
    size_t len; const char * err = NULL; uint8_t * buf;

    while ((buf = nl_ledger_next(f, &len, &err))) {
        nl_tx_view_t v; const char * why = NULL;
        char idhex[65] = "-", ahex[65] = "-";
        if (nl_tx_parse(buf, len, &v, &why) == 0 && nl_tx_verify(&v, &why) == 0) {
            uint8_t id[32]; nl_tx_id(v.hdr, id); nl_hex(id, 32, idhex); nl_hex(v.hdr->agent_id, 32, ahex);
            if (have_want && memcmp(v.hdr->agent_id, want, 32)) why = "signed by an unexpected agent";
            int a = -1;
            for (int j = 0; j < n_ag; j++) if (!memcmp(ag[j].agent, v.hdr->agent_id, 32)) { a = j; break; }
            if (!why) {
                if (a < 0) {
                    if (n_ag == MAX_AGENTS) why = "too many agents";
                    else if (v.hdr->seq != 0) why = "chain broken: this agent's earlier message(s) are missing or invalid";
                    else { uint8_t z[32] = {0}; if (memcmp(v.hdr->prev_id, z, 32)) why = "first message has a non-zero prev_id"; }
                    if (!why) { a = n_ag++; memcpy(ag[a].agent, v.hdr->agent_id, 32); }
                } else {
                    if (v.hdr->seq != ag[a].next_seq) why = "sequence gap or replayed message";
                    else if (memcmp(v.hdr->prev_id, ag[a].last_id, 32)) why = "chain broken: prev_id does not match";
                }
            }
            if (!why) { memcpy(ag[a].last_id, id, 32); ag[a].next_seq = v.hdr->seq + 1; }
            printf("#%-3d %s  agent %.12s  seq %-4llu id %.16s  %s\n", n, why ? "FAIL" : "ok  ", ahex,
                   (unsigned long long) v.hdr->seq, idhex, why ? why : "");
        } else {
            printf("#%-3d FAIL  %s\n", n, why ? why : "unparseable");
        }
        if (why) bad++;
        n++; free(buf);
    }
    if (err) { printf("ledger error after record %d: %s\n", n, err); bad++; }
    fclose(f);
    printf("\n%d messages, %d failed, %d agent(s)  ->  %s\n", n, bad, n_ag, bad ? "TRANSPORT FAIL" : "TRANSPORT OK");
    return bad ? 2 : 0;
}

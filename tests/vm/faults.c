/* SPDX-License-Identifier: MIT */
/* An operand that cannot be read: the emulated instruction must fail exactly
 * as a plain load from the same address does — same signal, same si_code, same
 * si_addr, whichever handlers are installed.  The plain load is the reference
 * in every case, so the test holds on any kernel and says nothing about which
 * signal is right: linux(4) on FreeBSD, for one, looks a PROT_NONE page up as
 * SIGBUS.  Runs as an ordinary program where the emulator is on (or on a CPU
 * that has the instructions, which validates the test itself).
 *
 *   cc -O2 -o faults faults.c        # Linux or FreeBSD
 */
#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

enum { MOV64, POPCNT, CRC32Q, MOVDQA, PCMPISTRI, PCMPGTQ, AESENC, PCLMUL };
static const char *const iname[] = { "movq", "popcnt", "crc32q", "movdqa", "pcmpistri", "pcmpgtq", "aesenc", "pclmulqdq" };
static const char *const hname[] = { "none", "SEGV", "BUS", "SEGV+BUS" };
struct outcome { int killed, sig, code; long off; };
static uint8_t *origin; static int out;
static int cases, bad;

static void handler(int sig, siginfo_t *si, void *uc)
{
    (void) uc;
    struct outcome o = { 0, sig, si->si_code, (long) ((uint8_t *) si->si_addr - origin) };
    (void) !write(out, &o, sizeof o); _exit(0);
}
static struct outcome run(int insn, uint8_t *ea, uint8_t *base, int handlers)
{
    struct outcome o = { -1, 0, 0, 0 }; int p[2], st;
    if (pipe(p)) { perror("pipe"); exit(2); }
    fflush(stdout); origin = base;
    pid_t c = fork();
    if (c == 0) {
        struct sigaction sa; memset(&sa, 0, sizeof sa);
        out = p[1]; sa.sa_sigaction = handler; sa.sa_flags = SA_SIGINFO;
        if (handlers & 1) sigaction(SIGSEGV, &sa, NULL);
        if (handlers & 2) sigaction(SIGBUS, &sa, NULL);
        uint64_t r = 0;
        switch (insn) {
        case MOV64:     __asm__ volatile("movq (%1),%0" : "=r"(r) : "r"(ea)); break;
        case POPCNT:    __asm__ volatile("popcntq (%1),%0" : "=r"(r) : "r"(ea) : "cc"); break;
        case CRC32Q:    __asm__ volatile("crc32q (%1),%0" : "+r"(r) : "r"(ea)); break;
        case MOVDQA:    __asm__ volatile("movdqa (%0),%%xmm1" : : "r"(ea) : "xmm1"); break;
        case PCMPISTRI: __asm__ volatile("pcmpistri $12,(%0),%%xmm1" : : "r"(ea) : "xmm1", "rcx", "cc"); break;
        case PCMPGTQ:   __asm__ volatile("pcmpgtq (%0),%%xmm1" : : "r"(ea) : "xmm1"); break;
        case AESENC:    __asm__ volatile("aesenc (%0),%%xmm1" : : "r"(ea) : "xmm1"); break;
        case PCLMUL:    __asm__ volatile("pclmulqdq $0,(%0),%%xmm1" : : "r"(ea) : "xmm1"); break;
        }
        _exit(7);                                            /* it returned: no fault */
    }
    close(p[1]);
    if (read(p[0], &o, sizeof o) != sizeof o) memset(&o, 0, sizeof o);
    close(p[0]); waitpid(c, &st, 0);
    if (WIFSIGNALED(st)) o.killed = WTERMSIG(st); else if (WEXITSTATUS(st) == 7) o.killed = -7;
    return o;
}
static void print(const char *who, struct outcome o)
{
    if (o.killed == -7) printf("  %-10s no fault\n", who);
    else if (o.killed) printf("  %-10s killed by signal %d\n", who, o.killed);
    else printf("  %-10s handler: signal %d, si_code %d, si_addr base%+ld\n", who, o.sig, o.code, o.off);
}
/* An SSE operand must be 16-byte aligned, so only the 8-byte forms straddle a
 * page.  The reference for the wide ones is the aligned load: Core 2 splits
 * movdqu in two and reports the second half, base+8, as the address. */
static void compare(const char *where, uint8_t *ea, uint8_t *base, int wide, int by_ip)
{
    for (int h = 0; h < 4; h++) {
        struct outcome ref = run(wide ? MOVDQA : MOV64, ea, base, h);
        for (int i = wide ? PCMPISTRI : POPCNT; i <= (wide ? PCLMUL : CRC32Q); i++) {
            struct outcome got = run(i, ea, base, h);
            if (by_ip) got.off = ref.off;                    /* si_addr is the instruction's own address */
            cases++;
            if (memcmp(&got, &ref, sizeof got) == 0 && ref.killed != -7) continue;
            bad++;
            printf("not ok: %s, handlers %s\n", where, hname[h]);
            print(iname[wide ? MOVDQA : MOV64], ref); print(iname[i], got);
        }
    }
}
int main(void)
{
    static char buf[1 << 14]; setvbuf(stdout, buf, _IOLBF, sizeof buf);
    const int rw = PROT_READ | PROT_WRITE, anon = MAP_PRIVATE | MAP_ANONYMOUS;
    uint8_t *none = mmap(NULL, 4096, PROT_NONE, anon, -1, 0);
    uint8_t *half = mmap(NULL, 8192, rw, anon, -1, 0);
    memset(half, 1, 8192); mprotect(half + 4096, 4096, PROT_NONE);
    char name[] = "/tmp/opemu-faults.XXXXXX"; int f = mkstemp(name); unlink(name);
    uint8_t *eof = mmap(NULL, 4096, PROT_READ, MAP_SHARED, f, 0);
    uint8_t *gap = mmap(NULL, 12288, rw, anon, -1, 0);       /* last: nothing may reuse the hole */
    memset(gap, 1, 4096); munmap(gap + 4096, 4096);
    for (int wide = 0; wide < 2; wide++) {
        compare("PROT_NONE", none + 64, none, wide, 0);
        compare("unmapped", gap + 4096 + 64, gap + 4096, wide, 0);
        compare("past the end of a file", eof + 64, eof, wide, 0);
        compare("non-canonical address", (uint8_t *) 0x0123456789abcde0ULL, NULL, wide, 1);
    }
    compare("8 bytes into an unmapped page", gap + 4093, gap + 4096, 0, 0);
    compare("8 bytes into a PROT_NONE page", half + 4093, half + 4096, 0, 0);
    printf("OPEMU-FAULTS: %s (%d cases, %d unlike a plain load)\n", bad ? "FAIL" : "PASS", cases, bad);
    return bad != 0;
}

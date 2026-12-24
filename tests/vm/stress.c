/* SPDX-License-Identifier: MIT */
/* The emulated instructions under context switches and a signal storm.  Every
 * thread carries its own pattern in all sixteen XMM registers across each
 * instruction, and the signal handler clobbers them and runs emulated
 * instructions of its own: a kernel that read or wrote another thread's FPU
 * state, or lost ours, shows up as a mismatch.  The expected results are
 * computed without the instructions under test.  Runs as an ordinary program.
 *
 *   cc -O2 -pthread -o stress stress.c && ./stress THREADS SECONDS   # Linux or FreeBSD
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static volatile int stop; static volatile unsigned long loops, sigs, bad;
static uint32_t crc_ref(uint32_t c, uint64_t v) { for (int i = 0; i < 64; i++) { uint32_t b = (c ^ (uint32_t)(v >> i)) & 1; c = (c >> 1) ^ (b ? 0x82F63B78u : 0); } return c; }
static unsigned pop_ref(uint64_t v) { unsigned n = 0; while (v) { v &= v - 1; n++; } return n; }
static void clmul_ref(uint64_t a, uint64_t b, uint64_t r[2]) { r[0] = r[1] = 0; for (int i = 0; i < 64; i++) if (b >> i & 1) { r[0] ^= a << i; if (i) r[1] ^= a >> (64 - i); } }
static uint64_t rnd(uint64_t *s) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s; }
#define L(n) "movdqu " #n "*16(%[in]),%%xmm" #n "\n\t"
#define W(n) "movdqu %%xmm" #n "," #n "*16(%[out])\n\t"
#define ALL(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#define CL "xmm0","xmm1","xmm2","xmm3","xmm4","xmm5","xmm6","xmm7","xmm8","xmm9","xmm10","xmm11","xmm12","xmm13","xmm14","xmm15"
static void on_sig(int s) { (void)s; uint64_t v = 0xdeadbeefcafef00dULL, r;
    __asm__ volatile("pcmpeqd %%xmm3,%%xmm3\n\tpcmpeqd %%xmm13,%%xmm13\n\taesenc %%xmm3,%%xmm13\n\tpxor %%xmm7,%%xmm7\n\tpclmulqdq $1,%%xmm13,%%xmm7\n\tpopcnt %1,%0" : "=r"(r) : "r"(v) : "xmm3", "xmm7", "xmm13", "cc");
    if (r != 42) __atomic_add_fetch(&bad, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&sigs, 1, __ATOMIC_RELAXED); }
static void fail(const char *w) { if (__atomic_add_fetch(&bad, 1, __ATOMIC_RELAXED) < 6) { fprintf(stderr, "MISMATCH %s\n", w); } }
static void *work(void *a) {
    uint64_t s = 0x9e3779b97f4a7c15ULL * ((uintptr_t)a + 1), in[32], out[32], v, r, ref[2]; uint32_t idx; unsigned long n = 0;
    while (!stop) {
        for (int i = 0; i < 32; i++) in[i] = rnd(&s) | 0x0101010101010101ULL;            /* no zero bytes: full-length strings */
        v = in[5];
        /* pclmulqdq xmm2,xmm9 */
        __asm__ volatile(ALL(L) "pclmulqdq $0x10,%%xmm2,%%xmm9\n\t" ALL(W) : : [in] "r"(in), [out] "r"(out) : CL, "memory");
        clmul_ref(in[18], in[5], ref); if (memcmp(out + 18, ref, 16)) fail("pclmulqdq result");
        memcpy(out + 18, in + 18, 16); if (memcmp(in, out, sizeof in)) fail("xmm around pclmulqdq");
        /* pcmpistri: first byte of xmm1's set that occurs in xmm14 (equal any) */
        __asm__ volatile(ALL(L) "pcmpistri $0,%%xmm14,%%xmm1\n\tmov %%ecx,%[i]\n\t" ALL(W) : [i] "=&r"(idx) : [in] "r"(in), [out] "r"(out) : CL, "rcx", "cc", "memory");
        { const uint8_t *set = (uint8_t *)(in + 2), *str = (uint8_t *)(in + 28); uint32_t e = 16; for (int i = 15; i >= 0; i--) if (memchr(set, str[i], 16)) e = i; if (e != idx) fail("pcmpistri index"); }
        if (memcmp(in, out, sizeof in)) fail("xmm around pcmpistri");
        /* aesenc then aesenclast and their inverses restore the block */
        __asm__ volatile(ALL(L) "aesenclast %%xmm4,%%xmm15\n\tpxor %%xmm4,%%xmm15\n\tpxor %%xmm0,%%xmm0\n\taesdeclast %%xmm0,%%xmm15\n\tmovdqu 0(%[in]),%%xmm0\n\t" ALL(W) : : [in] "r"(in), [out] "r"(out) : CL, "memory");
        if (memcmp(in, out, sizeof in)) fail("aes round trip / xmm");
        __asm__ volatile("popcnt %1,%0" : "=r"(r) : "r"(v) : "cc"); if (r != pop_ref(v)) fail("popcnt");
        r = (uint32_t)in[6]; __asm__ volatile("crc32q %1,%0" : "+r"(r) : "r"(v)); if (r != crc_ref((uint32_t)in[6], v)) fail("crc32");
        n++;
    }
    __atomic_add_fetch(&loops, n, __ATOMIC_RELAXED); return 0;
}
int main(int c, char **v) {
    int nt = c > 1 ? atoi(v[1]) : 6, sec = c > 2 ? atoi(v[2]) : 10; pthread_t t[64];
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_handler = on_sig; sa.sa_flags = SA_RESTART; sigaction(SIGUSR1, &sa, 0);
    for (long i = 0; i < nt; i++) pthread_create(&t[i], 0, work, (void *)i);
    time_t end = time(0) + sec; unsigned k = 0;
    while (time(0) < end) { pthread_kill(t[k++ % nt], SIGUSR1); usleep(500); }
    stop = 1; for (int i = 0; i < nt; i++) pthread_join(t[i], 0);
    printf("OPEMU-STRESS: %s (%d threads, %d s, %lu loops of 6 instructions, %lu signals, %lu mismatches)\n", bad || !loops || !sigs ? "FAIL" : "PASS", nt, sec, loops, sigs, bad);
    return bad || !loops || !sigs;
}

/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * opemu: emulate, from the #UD trap, the instructions a Penryn-class CPU
 * lacks: SSE4.2 (POPCNT, CRC32, PCMPGTQ, PCMPxSTRx), AES-NI and PCLMULQDQ,
 * for native and linux(4) processes alike.
 *
 * This is opemu-linux's emulator with FreeBSD plumbing.  opemu-core.c does
 * the arithmetic and opemu-match.h the decoding; both are that project's
 * files, shared with its Linux patch and its tests.  options UD_EMULATE is
 * its CONFIG_X86_UD_EMULATE, and the switches mean the same:
 *
 *   hw.opemu.enable	tunable and sysctl; reads 0 when the CPU has every
 *			instruction or the self-check failed at boot
 *   hw.opemu.trace	log each user #UD that is refused (rate limited)
 *   hw.opemu.stats	traps served, per instruction family
 *
 * Invariants:
 *   - user memory is only read: the instruction bytes and one source operand,
 *     at most 16 bytes each, through copyin(), which may page them in;
 *   - the only state written is the thread's general registers, its six
 *     arithmetic flags and its XMM registers;
 *   - a #UD that is not ours stays one (SIGILL), and an operand that cannot
 *     be read becomes the fault the real instruction would have taken.
 *
 * As on Linux, an emulated instruction raises no #DB with PSL_T set: a
 * debugger's single step lands one instruction late.
 */

#include <sys/param.h>
#include <sys/systm.h>
#include <sys/counter.h>
#include <sys/kernel.h>
#include <sys/malloc.h>
#include <sys/pcpu.h>
#include <sys/proc.h>
#include <sys/sysctl.h>
#include <sys/syslog.h>
#include <sys/time.h>

#include <vm/vm.h>
#include <vm/vm_param.h>

#include <machine/fpu.h>
#include <machine/frame.h>
#include <machine/md_var.h>
#include <machine/opemu.h>
#include <machine/pcb.h>
#include <machine/pte.h>
#include <machine/specialreg.h>
#include <machine/trap.h>

#include "opemu-core.h"
#include "opemu-match.h"
#include "opemu-match-vectors.h"

/* ---- switches and counters ---------------------------------------------- */
enum opemu_family {
	F_POPCNT, F_CRC32, F_PCMPGTQ, F_PCMPISTRI, F_PCMPISTRM, F_PCMPESTRI,
	F_PCMPESTRM, F_PCLMULQDQ, F_AES, F_AESKEYGEN,
	F_UNHANDLED,		/* a user #UD that was not ours */
	F_COMPAT32,		/* 32-bit process: refused */
	F_SEGV,			/* operand not readable */
	F_NR
};

static bool __read_mostly opemu_enabled;
static int enable_param = 1;
static int opemu_trace;
static int selfcheck_ok;
static bool __read_mostly emulate_popcnt, emulate_sse42, emulate_aes;
static bool __read_mostly emulate_pclmul, emulate_any;
static counter_u64_t __read_mostly opemu_count[F_NR];

static void
opemu_apply_enable(void)
{
	opemu_enabled = enable_param != 0 && emulate_any && selfcheck_ok != 0;
}

static int
opemu_sysctl_enable(SYSCTL_HANDLER_ARGS)
{
	int error, val;

	val = opemu_enabled;
	error = sysctl_handle_int(oidp, &val, 0, req);
	if (error != 0 || req->newptr == NULL)
		return (error);
	enable_param = val;
	opemu_apply_enable();
	return (0);
}

SYSCTL_NODE(_hw, OID_AUTO, opemu, CTLFLAG_RW | CTLFLAG_MPSAFE, 0,
    "Emulation of user instructions the CPU lacks");
SYSCTL_PROC(_hw_opemu, OID_AUTO, enable,
    CTLTYPE_INT | CTLFLAG_RWTUN | CTLFLAG_NOFETCH | CTLFLAG_MPSAFE, NULL, 0,
    opemu_sysctl_enable, "I",
    "Emulate SSE4.2, POPCNT, AES-NI and PCLMULQDQ for user space");
SYSCTL_INT(_hw_opemu, OID_AUTO, trace, CTLFLAG_RWTUN, &opemu_trace, 0,
    "Log each user #UD this emulator refuses (rate limited)");
SYSCTL_INT(_hw_opemu, OID_AUTO, selfcheck_ok, CTLFLAG_RD, &selfcheck_ok, 0,
    "The decoder agreed with every known instruction at boot");
SYSCTL_NODE(_hw_opemu, OID_AUTO, stats, CTLFLAG_RD | CTLFLAG_MPSAFE, 0,
    "Traps served, per instruction family");
#define	OPEMU_STAT(name, f)						\
	SYSCTL_COUNTER_U64(_hw_opemu_stats, OID_AUTO, name, CTLFLAG_RD,	\
	    &opemu_count[f], #name)
OPEMU_STAT(popcnt, F_POPCNT);
OPEMU_STAT(crc32, F_CRC32);
OPEMU_STAT(pcmpgtq, F_PCMPGTQ);
OPEMU_STAT(pcmpistri, F_PCMPISTRI);
OPEMU_STAT(pcmpistrm, F_PCMPISTRM);
OPEMU_STAT(pcmpestri, F_PCMPESTRI);
OPEMU_STAT(pcmpestrm, F_PCMPESTRM);
OPEMU_STAT(pclmulqdq, F_PCLMULQDQ);
OPEMU_STAT(aes, F_AES);
OPEMU_STAT(aeskeygen, F_AESKEYGEN);
OPEMU_STAT(unhandled, F_UNHANDLED);
OPEMU_STAT(compat32, F_COMPAT32);
OPEMU_STAT(segv, F_SEGV);

/* ---- registers ---------------------------------------------------------- */
#define	XMM_RD(n) case n: __asm __volatile("movdqu %%xmm" #n ",%0" : "=m" (*(uint8_t (*)[16])b)); break
#define	XMM_WR(n) case n: __asm __volatile("movdqu %0,%%xmm" #n : : "m" (*(const uint8_t (*)[16])b)); break
#define	XMM_ALL(op) op(0); op(1); op(2); op(3); op(4); op(5); op(6); op(7);	\
	op(8); op(9); op(10); op(11); op(12); op(13); op(14); op(15)

static void
xmm_read(int n, uint8_t b[16])
{
	switch (n) { XMM_ALL(XMM_RD); }
}

static void
xmm_write(int n, const uint8_t b[16])
{
	switch (n) { XMM_ALL(XMM_WR); }
}

static register_t *
gpr(struct trapframe *f, u_int r)
{
	switch (r & 15) {
	case 0: return (&f->tf_rax);
	case 1: return (&f->tf_rcx);
	case 2: return (&f->tf_rdx);
	case 3: return (&f->tf_rbx);
	case 4: return (&f->tf_rsp);
	case 5: return (&f->tf_rbp);
	case 6: return (&f->tf_rsi);
	case 7: return (&f->tf_rdi);
	case 8: return (&f->tf_r8);
	case 9: return (&f->tf_r9);
	case 10: return (&f->tf_r10);
	case 11: return (&f->tf_r11);
	case 12: return (&f->tf_r12);
	case 13: return (&f->tf_r13);
	case 14: return (&f->tf_r14);
	default: return (&f->tf_r15);
	}
}

static void
gpr_write(struct trapframe *f, u_int r, uint64_t v, u_int bytes)
{
	register_t *p = gpr(f, r);

	if (bytes == 2)
		*p = (*p & ~0xffffUL) | (v & 0xffff);
	else if (bytes == 4)
		*p = (uint32_t)v;
	else
		*p = v;
}

static void
set_flags(struct trapframe *f, uint64_t fl)
{
	f->tf_rflags = (f->tf_rflags & ~(uint64_t)EMU_FL_ALL) | fl;
}

/* ---- execution ---------------------------------------------------------- */
static bool
ours(enum opemu_op op)
{
	switch (op) {
	case OPEMU_OP_NONE:
		return (false);
	case OPEMU_OP_POPCNT:
		return (emulate_popcnt);
	case OPEMU_OP_PCLMULQDQ:
		return (emulate_pclmul);
	case OPEMU_OP_AESIMC: case OPEMU_OP_AESENC: case OPEMU_OP_AESENCLAST:
	case OPEMU_OP_AESDEC: case OPEMU_OP_AESDECLAST:
	case OPEMU_OP_AESKEYGENASSIST:
		return (emulate_aes);
	default:
		return (emulate_sse42);
	}
}

/*
 * The CPU's XMM registers are curthread's from critical_enter() to
 * critical_exit(): eager switching leaves them loaded on the way in from user
 * mode, and fpudna() loads them again where they are not.
 */
static enum opemu_family
execute_xmm(struct trapframe *f, const struct opemu_insn *d,
    const uint8_t mem[16])
{
	uint8_t a[16], b[16], r[16], save[4][16];
	enum opemu_family fam;
	uint64_t fl;
	uint32_t idx;
	int i;

	critical_enter();
	if (PCPU_GET(fpcurthread) != curthread)
		fpudna();

	xmm_read(d->reg, a);
	if (d->is_mem)
		memcpy(b, mem, 16);
	else
		xmm_read(d->rm, b);

	switch (d->op) {
	case OPEMU_OP_PCMPGTQ:
		sse42emu_pcmpgtq(a, b);
		xmm_write(d->reg, a);
		fam = F_PCMPGTQ;
		break;
	case OPEMU_OP_PCMPISTRI: case OPEMU_OP_PCMPISTRM:
	case OPEMU_OP_PCMPESTRI: case OPEMU_OP_PCMPESTRM:
		/* The core borrows xmm12..xmm15. */
		for (i = 0; i < 4; i++)
			xmm_read(12 + i, save[i]);
		idx = 0;
		fl = 0;
		if (d->op == OPEMU_OP_PCMPESTRI || d->op == OPEMU_OP_PCMPESTRM) {
			int64_t la = d->rexw ? f->tf_rax : (int32_t)f->tf_rax;
			int64_t lb = d->rexw ? f->tf_rdx : (int32_t)f->tf_rdx;

			la = MAX(-64, MIN(64, la));
			lb = MAX(-64, MIN(64, lb));
			sse42emu_pcmpestr(a, b, d->imm, la, lb, &idx, r, &fl);
			fam = d->op == OPEMU_OP_PCMPESTRI ? F_PCMPESTRI :
			    F_PCMPESTRM;
		} else {
			sse42emu_pcmpistr(a, b, d->imm, &idx, r, &fl);
			fam = d->op == OPEMU_OP_PCMPISTRI ? F_PCMPISTRI :
			    F_PCMPISTRM;
		}
		for (i = 0; i < 4; i++)
			xmm_write(12 + i, save[i]);
		if (fam == F_PCMPISTRI || fam == F_PCMPESTRI)
			f->tf_rcx = idx;
		else
			xmm_write(0, r);
		set_flags(f, fl);
		break;
	case OPEMU_OP_PCLMULQDQ:
		sse42emu_pclmul(r, a, b, d->imm);
		xmm_write(d->reg, r);
		fam = F_PCLMULQDQ;
		break;
	case OPEMU_OP_AESKEYGENASSIST:
		sse42emu_aeskeygen(r, b, d->imm);
		xmm_write(d->reg, r);
		fam = F_AESKEYGEN;
		break;
	default:
		sse42emu_aes(a, b,
		    d->op == OPEMU_OP_AESIMC ? SSE42EMU_AESIMC :
		    d->op == OPEMU_OP_AESENC ? SSE42EMU_AESENC :
		    d->op == OPEMU_OP_AESENCLAST ? SSE42EMU_AESENCLAST :
		    d->op == OPEMU_OP_AESDEC ? SSE42EMU_AESDEC :
		    SSE42EMU_AESDECLAST);
		xmm_write(d->reg, a);
		fam = F_AES;
		break;
	}
	critical_exit();
	return (fam);
}

/* ---- the trap ------------------------------------------------------------ */

/*
 * The instruction bytes, at most 16.  The window may reach into a page that is
 * not mapped, which the instruction itself does not touch.
 */
static int
opemu_fetch(uint64_t rip, uint8_t buf[16])
{
	size_t n = PAGE_SIZE - (rip & PAGE_MASK);

	if (copyin((void *)rip, buf, 16) == 0)
		return (16);
	if (n < 16 && copyin((void *)rip, buf, n) == 0)
		return (n);
	return (0);
}

/*
 * The operand cannot be read: turn the frame into the fault the instruction
 * itself would have taken.  trap() goes on with that one.
 */
static void
operand_fault(struct trapframe *f, uint64_t ea, size_t size)
{
	size_t n = PAGE_SIZE - (ea & PAGE_MASK);
	uint8_t tmp[16];

	if (n < size && copyin((void *)ea, tmp, n) == 0)
		ea += n;
	if ((uint64_t)((int64_t)(ea << 16) >> 16) != ea) {
		f->tf_trapno = T_PROTFLT;
		f->tf_err = 0;
	} else {
		f->tf_trapno = T_PAGEFLT;
		f->tf_err = PGEX_U;
		f->tf_addr = ea;
	}
}

bool
opemu_fixup_ud(struct trapframe *f)
{
	static struct timeval last;
	static int pps;
	struct opemu_insn d;
	struct pcb *pcb = curthread->td_pcb;
	uint8_t raw[16] = { 0 }, buf[16], mem[16];
	uint64_t ea, segbase, val, fl;
	enum opemu_family fam;
	int i, n, nraw, skipped;
	bool addr32;

	/* A process that ran with interrupts off (iopl 3, cli) gets no help. */
	if (!opemu_enabled || (f->tf_rflags & PSL_I) == 0)
		return (false);
	if (f->tf_cs != _ucodesel) {
		counter_u64_add(opemu_count[F_COMPAT32], 1);
		return (false);
	}

	/*
	 * opemu_match() leaves segment and address-size overrides to its
	 * caller: take them out here and apply them to the address below.
	 */
	nraw = opemu_fetch(f->tf_rip, raw);
	segbase = 0;
	addr32 = false;
	skipped = 0;
	for (i = n = 0; i < nraw; i++) {
		if (raw[i] == 0x64 || raw[i] == 0x65) {
			update_pcb_bases(pcb);
			segbase = raw[i] == 0x64 ? pcb->pcb_fsbase :
			    pcb->pcb_gsbase;
			skipped++;
		} else if (raw[i] == 0x67) {
			addr32 = true;
			skipped++;
		} else if (raw[i] == 0x2e || raw[i] == 0x36 ||
		    raw[i] == 0x3e || raw[i] == 0x26) {
			skipped++;
		} else if (raw[i] == 0x66 || raw[i] == 0xf2 ||
		    raw[i] == 0xf3) {
			buf[n++] = raw[i];
		} else
			break;
	}
	while (i < nraw)
		buf[n++] = raw[i++];

	if (opemu_match(buf, n, &d) == 0 || !ours(d.op) ||
	    d.len + skipped > 15) {
		counter_u64_add(opemu_count[F_UNHANDLED], 1);
		if (opemu_trace != 0 && ppsratecheck(&last, &pps, 10))
			log(LOG_INFO, "opemu: unhandled user #UD at %#lx: "
			    "%16D (pid %d, %s)\n", f->tf_rip, raw, " ",
			    curproc->p_pid, curthread->td_name);
		return (false);
	}

	if (d.is_mem) {
		ea = opemu_match_ea(&d, f->tf_rip + d.len + skipped,
		    d.base >= 0 ? *gpr(f, d.base) : 0,
		    d.index >= 0 ? *gpr(f, d.index) : 0);
		if (addr32)
			ea = (uint32_t)ea;
		ea += segbase;
		if (copyin((void *)ea, mem, d.src_bytes) != 0) {
			operand_fault(f, ea, d.src_bytes);
			counter_u64_add(opemu_count[F_SEGV], 1);
			return (false);
		}
	}

	if (d.src_bytes == 16) {
		fam = execute_xmm(f, &d, mem);
	} else {
		val = 0;
		if (d.is_mem)
			memcpy(&val, mem, d.src_bytes);
		else if (d.src_bytes == 1 && !d.has_rex && d.rm >= 4)
			val = (*gpr(f, d.rm - 4) >> 8) & 0xff;	/* ah..bh */
		else {
			val = *gpr(f, d.rm);
			if (d.src_bytes < 8)
				val &= (1UL << (8 * d.src_bytes)) - 1;
		}
		if (d.op == OPEMU_OP_POPCNT) {
			val = sse42emu_popcnt(val, d.src_bytes, &fl);
			gpr_write(f, d.reg, val, d.src_bytes);
			set_flags(f, fl);
			fam = F_POPCNT;
		} else {
			val = sse42emu_crc32((uint32_t)*gpr(f, d.reg), val,
			    d.src_bytes);
			gpr_write(f, d.reg, val, d.rexw ? 8 : 4);
			fam = F_CRC32;
		}
	}
	f->tf_rip += d.len + skipped;
	counter_u64_add(opemu_count[fam], 1);
	return (true);
}

/* ---- boot ----------------------------------------------------------------- */
static int
opemu_selfcheck(void)
{
	const struct opemu_match_vector *v;
	struct opemu_insn d;
	int bad, i, got;

	for (bad = i = 0; i < OPEMU_MATCH_NR_VECTORS; i++) {
		v = &opemu_match_vectors[i];
		got = opemu_match(v->bytes, v->n, &d);
		if (got != v->want_len || (got != 0 && d.op != v->want_op)) {
			printf("opemu: self-check: wrong on %s\n", v->what);
			bad++;
		}
	}
	return (bad);
}

static void
opemu_init(const void *arg __unused)
{
	int bad, i;

	for (i = 0; i < F_NR; i++)
		opemu_count[i] = counter_u64_alloc(M_WAITOK);

	emulate_popcnt = (cpu_feature2 & CPUID2_POPCNT) == 0;
	emulate_sse42 = (cpu_feature2 & CPUID2_SSE42) == 0;
	emulate_aes = (cpu_feature2 & CPUID2_AESNI) == 0;
	emulate_pclmul = (cpu_feature2 & CPUID2_PCLMULQDQ) == 0;
	emulate_any = emulate_popcnt || emulate_sse42 || emulate_aes ||
	    emulate_pclmul;

	sse42emu_core_init();		/* the tables, never inside a trap */

	bad = opemu_selfcheck();
	selfcheck_ok = bad == 0;
	if (bad != 0)
		printf("opemu: self-check: %d of %d vectors are wrong, "
		    "emulation stays off\n", bad, OPEMU_MATCH_NR_VECTORS);

	TUNABLE_INT_FETCH("hw.opemu.enable", &enable_param);
	opemu_apply_enable();
	if (!emulate_any)
		printf("opemu: CPU has SSE4.2, POPCNT, AES-NI and PCLMULQDQ: "
		    "nothing to emulate\n");
	else
		printf("opemu: emulating for user space:%s%s%s%s%s\n",
		    emulate_popcnt ? " popcnt" : "",
		    emulate_sse42 ? " sse4.2" : "",
		    emulate_aes ? " aes-ni" : "",
		    emulate_pclmul ? " pclmulqdq" : "",
		    opemu_enabled ? "" : " (disabled)");
}
SYSINIT(opemu, SI_SUB_EXEC, SI_ORDER_ANY, opemu_init, NULL);

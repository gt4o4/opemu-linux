/*-
 * SPDX-License-Identifier: BSD-2-Clause
 */
#ifndef _MACHINE_OPEMU_H_
#define	_MACHINE_OPEMU_H_

#ifdef _KERNEL

struct trapframe;

/*
 * Emulate a user-mode #UD raised by an SSE4.2, POPCNT, AES-NI or PCLMULQDQ
 * instruction the CPU lacks (options UD_EMULATE).  Returns true when the
 * instruction was executed and the trap is finished.  Otherwise the frame
 * tells what to raise: still T_PRIVINFLT when the instruction is not ours,
 * or the fault its memory operand would have taken.
 */
bool	opemu_fixup_ud(struct trapframe *frame);

#endif /* _KERNEL */
#endif /* !_MACHINE_OPEMU_H_ */

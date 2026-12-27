// SPDX-License-Identifier: GPL-2.0-only
/*
 * Gives a thread a TPIDRRO_EL0 that persists, as XNU does for Darwin's TSD
 * base. Linux zeroes the register when it switches to a native task; a preempt
 * notifier writes the thread's value back after that, before EL0 runs again.
 */

#include <linux/compat.h>
#include <linux/fs.h>
#include <linux/miscdevice.h>
#include <linux/module.h>
#include <linux/preempt.h>
#include <linux/rcupdate.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/tracepoint.h>
#include <linux/uaccess.h>
#include <trace/events/sched.h>
#include <asm/mmu.h>
#include <asm/sysreg.h>

#include "rosemary.h"

#ifndef CONFIG_ARM64
#error "TPIDRRO_EL0 is an arm64 register"
#endif
#ifndef CONFIG_PREEMPT_NOTIFIERS
#error "the kernel needs CONFIG_PREEMPT_NOTIFIERS (selected by CONFIG_KVM)"
#endif
#ifndef CONFIG_TRACEPOINTS
#error "the kernel needs CONFIG_TRACEPOINTS to learn of thread exit and exec"
#endif

struct rosemary_thread {
	struct preempt_notifier pn;
	struct rcu_head rcu;
	u64 tpidrro;
};

/*
 * Write back this thread's TPIDRRO_EL0 after tls_thread_switch() cleared it.
 * Coexistence with a VHE KVM vCPU on the same thread is unsupported because
 * KVM's preempt notifier may load guest TPIDRRO_EL0 before this runs.
 */
static void rosemary_sched_in(struct preempt_notifier *pn, int cpu)
{
	write_sysreg(READ_ONCE(container_of(pn, struct rosemary_thread, pn)->tpidrro),
		     tpidrro_el0);
}

/* The next task's __switch_to sets its own TPIDRRO_EL0. */
static void rosemary_sched_out(struct preempt_notifier *pn,
			       struct task_struct *next)
{
}

static struct preempt_ops rosemary_ops = {
	.sched_in = rosemary_sched_in,
	.sched_out = rosemary_sched_out,
};

/* Only current changes its own notifier list, so reading it needs no lock. */
static struct rosemary_thread *rosemary_current(void)
{
	struct preempt_notifier *pn;

	hlist_for_each_entry(pn, &current->preempt_notifiers, link)
		if (pn->ops == &rosemary_ops)
			return container_of(pn, struct rosemary_thread, pn);
	return NULL;
}

/*
 * The scheduler walks current's list on this CPU, so it is changed only with
 * preemption off. Tracepoint callbacks defer slab free via kfree_rcu so they
 * remain safe under atomic and PREEMPT_RT contexts, whereas ioctl release
 * frees directly to avoid RCU callback buildup under rapid set/clear loops.
 */
static void rosemary_release(struct rosemary_thread *t, bool defer_free)
{
	preempt_disable();
	preempt_notifier_unregister(&t->pn);
	write_sysreg(0, tpidrro_el0);
	preempt_enable();
	if (defer_free)
		kfree_rcu(t, rcu);
	else
		kfree(t);
	module_put(THIS_MODULE);
}

static long rosemary_set_tpidrro(u64 value)
{
	struct rosemary_thread *t;

	if (is_compat_task() ||
	    unlikely(current->flags & (PF_KTHREAD | PF_EXITING)))
		return -EOPNOTSUPP;
#ifdef CONFIG_ARM64_TPIDRRO_CPU
	if (value && (test_thread_flag(TIF_TPIDRRO_CPU) ||
		      (current->mm &&
		       test_bit(MMCF_TPIDRRO_CPU_BIT,
				&current->mm->context.flags))))
		return -EBUSY;
#endif

	t = rosemary_current();
	if (!value) {
		if (t)
			rosemary_release(t, false);
		return 0;
	}
	if (!t) {
		t = kzalloc(sizeof(*t), GFP_KERNEL_ACCOUNT);
		if (!t)
			return -ENOMEM;
		/* Each live state pins the module, as its ops are in it. */
		if (!try_module_get(THIS_MODULE)) {
			kfree(t);
			return -ENODEV;
		}
		t->tpidrro = value;
		preempt_notifier_init(&t->pn, &rosemary_ops);
		preempt_disable();
		preempt_notifier_register(&t->pn);
	} else {
		preempt_disable();
		WRITE_ONCE(t->tpidrro, value);
	}
	write_sysreg(value, tpidrro_el0);
	preempt_enable();
	return 0;
}

static long rosemary_ioctl(struct file *file, unsigned int cmd,
			   unsigned long arg)
{
	void __user *user = (void __user *)arg;

	switch (cmd) {
	case ROSEMARY_IOC_VERSION: {
		__u32 version = ROSEMARY_ABI_VERSION;

		return copy_to_user(user, &version, sizeof(version)) ? -EFAULT : 0;
	}
	case ROSEMARY_IOC_INFO: {
		__u64 info = 0;

		if (arm64_kernel_unmapped_at_el0())
			info |= ROSEMARY_INFO_KPTI;
		return copy_to_user(user, &info, sizeof(info)) ? -EFAULT : 0;
	}
	case ROSEMARY_IOC_SET_TPIDRRO: {
		__u64 value;

		if (copy_from_user(&value, user, sizeof(value)))
			return -EFAULT;
		return rosemary_set_tpidrro(value);
	}
	default:
		return -ENOTTY;
	}
}

static const struct file_operations rosemary_fops = {
	.owner = THIS_MODULE,
	.unlocked_ioctl = rosemary_ioctl,
};

/* The register is only ever the caller's own, so anyone may open the device. */
static struct miscdevice rosemary_device = {
	.minor = MISC_DYNAMIC_MINOR,
	.name = "rosemary",
	.fops = &rosemary_fops,
	.mode = 0666,
};

/*
 * A dying or exec'ing task drops its state; otherwise the notifier would stay
 * linked into a freed task_struct, or the value would leak into the new image.
 */
static void rosemary_forget(struct task_struct *p)
{
	struct rosemary_thread *t;

	if (p != current)
		return;
	t = rosemary_current();
	if (t)
		rosemary_release(t, true);
}

static __maybe_unused void rosemary_on_exit_v1(void *data,
					       struct task_struct *p)
{
	rosemary_forget(p);
}

/* Linux 6.17+ added bool group_dead to sched_process_exit; match for kCFI. */
static __maybe_unused void rosemary_on_exit_v2(void *data,
					       struct task_struct *p,
					       bool group_dead)
{
	rosemary_forget(p);
}

static void rosemary_on_exec(void *data, struct task_struct *p, pid_t old_pid,
			     struct linux_binprm *bprm)
{
	rosemary_forget(p);
}

struct rosemary_probe {
	const char *name;
	void *fn;
	struct tracepoint *tp;
};

static struct rosemary_probe rosemary_probes[] = {
	{ .name = "sched_process_exit" },
	{ .name = "sched_process_exec", .fn = rosemary_on_exec },
};

/* These tracepoints are not exported by name. */
static void rosemary_find_tracepoint(struct tracepoint *tp, void *priv)
{
	size_t i;

	for (i = 0; i < ARRAY_SIZE(rosemary_probes); i++)
		if (!strcmp(tp->name, rosemary_probes[i].name))
			rosemary_probes[i].tp = tp;
}

static void rosemary_unregister_probes(size_t count)
{
	if (!count)
		return;
	while (count--)
		tracepoint_probe_unregister(rosemary_probes[count].tp,
					    rosemary_probes[count].fn, NULL);
	tracepoint_synchronize_unregister();
}

static int __init rosemary_init(void)
{
	size_t i;
	int err;

	/*
	 * Verify probe signatures against the target kernel's tracepoint
	 * prototypes so mismatches fail at compile time instead of trapping
	 * under kCFI at runtime.
	 */
	rosemary_probes[0].fn = _Generic(
		(check_trace_callback_type_sched_process_exit),
		void (*)(void (*)(void *, struct task_struct *)):
			(void *)rosemary_on_exit_v1,
		void (*)(void (*)(void *, struct task_struct *, bool)):
			(void *)rosemary_on_exit_v2);
	check_trace_callback_type_sched_process_exec(rosemary_on_exec);

	for_each_kernel_tracepoint(rosemary_find_tracepoint, NULL);
	for (i = 0; i < ARRAY_SIZE(rosemary_probes); i++) {
		if (!rosemary_probes[i].tp) {
			pr_err("rosemary: no %s tracepoint\n",
			       rosemary_probes[i].name);
			err = -ENOENT;
			goto unregister;
		}
		err = tracepoint_probe_register(rosemary_probes[i].tp,
						rosemary_probes[i].fn, NULL);
		if (err)
			goto unregister;
	}

	preempt_notifier_inc();
	err = misc_register(&rosemary_device);
	if (err) {
		preempt_notifier_dec();
		goto unregister;
	}
	return 0;

unregister:
	rosemary_unregister_probes(i);
	return err;
}

static void __exit rosemary_exit(void)
{
	misc_deregister(&rosemary_device);
	rosemary_unregister_probes(ARRAY_SIZE(rosemary_probes));
	preempt_notifier_dec();
}

module_init(rosemary_init);
module_exit(rosemary_exit);

MODULE_DESCRIPTION("Darwin-style TPIDRRO_EL0 for Rosemary guests");
MODULE_LICENSE("GPL");

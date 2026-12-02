/*** Tensor graphs on ggml backends.
 * @module lgml
 */

/*
 * Fused graph ops: one op for a chain of small ones. Each is a ggml
 * custom op with a C function for the CPU and, when the ggml Vulkan
 * backend takes custom shaders, a SPIR-V shader for the device.
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include <ggml-backend.h>
#include <lua.h>
#include <lauxlib.h>

#include "lgml.h"

#ifdef LGML_HAVE_SPV
struct ggml_vk_custom_op {
	const void	*spv;
	size_t		 spv_size;
	uint32_t	 push_size;
	uint32_t	 wg_denoms[3];
	void		(*setup)(const struct ggml_tensor *, void *, uint32_t[3]);
};

typedef void (*vk_register_fn)(ggml_custom_op_t, const struct ggml_vk_custom_op *);

static const uint32_t hc_add_spv[] =
#include "hc_add.spv.h"
;
static const uint32_t hc_mean_spv[] =
#include "hc_mean.spv.h"
;
static const uint32_t rel_mask_spv[] =
#include "rel_mask.spv.h"
;
static const uint32_t depth_mix_spv[] =
#include "depth_mix.spv.h"
;
static const uint32_t situ_spv[] =
#include "situ.spv.h"
;
static const uint32_t loop_gate_spv[] =
#include "loop_gate.spv.h"
;
static const uint32_t short_conv_spv[] =
#include "short_conv.spv.h"
;
#endif

/* True when the Vulkan backend runs the fused ops on the device. */
static int vk_fused;

static int register_vk(void);

/*
 * hc_add: d (T, HC, E) = r + o (T, E) * 2 * sigmoid(w (T, HC)).
 * Rows of d split across the threads.
 */
static void
hc_add_op(struct ggml_tensor *d, int ith, int nth, void *ud)
{
	const struct ggml_tensor *r = d->src[0], *o = d->src[1], *w = d->src[2];
	int64_t E = d->ne[0], HC = d->ne[1], rows = d->ne[1] * d->ne[2], row, e;
	int64_t per = (rows + nth - 1) / nth, r0 = per * ith;
	int64_t r1 = r0 + per < rows ? r0 + per : rows;

	(void)ud;
	for (row = r0; row < r1; row++) {
		const float *rr = (const float *)r->data + row * E;
		const float *oo = (const float *)o->data + (row / HC) * E;
		float *dd = (float *)d->data + row * E;
		float g = 2.0f / (1.0f + expf(-((const float *)w->data)[row]));

		for (e = 0; e < E; e++)
			dd[e] = rr[e] + oo[e] * g;
	}
}

#ifdef LGML_HAVE_SPV
static void
hc_add_setup(const struct ggml_tensor *d, void *push, uint32_t el[3])
{
	uint32_t *p = push;

	p[0] = (uint32_t)d->ne[0];
	p[1] = (uint32_t)d->ne[1];
	p[2] = (uint32_t)(d->ne[1] * d->ne[2]);
	el[0] = p[0];
	el[1] = p[2];
	el[2] = 1;
}
#endif

/*** Add a block output to each hyper-connection stream.
 * The result is r + o * 2 * sigmoid(w), with o broadcast over the
 * streams and w over the embedding. All f32 and contiguous.
 * @tparam graph g the graph
 * @tparam tensor r (T, HC, E) the streams
 * @tparam tensor o (T, E) the block output
 * @tparam tensor w (T, HC) the inject logits
 * @treturn tensor (T, HC, E)
 * @function graph:hc_add
 */
static int
g_hc_add(lua_State *L)
{
	register_vk();
	struct graph *g = lgml_check_graph(L, 1);
	struct tensor *r = lgml_operand(L, g, 2);
	struct tensor *o = lgml_operand(L, g, 3);
	struct tensor *w = lgml_operand(L, g, 4);
	struct ggml_tensor *args[3], *t;

	if (r->t->type != GGML_TYPE_F32 || o->t->type != GGML_TYPE_F32 || w->t->type != GGML_TYPE_F32 ||
	    !ggml_is_contiguous(r->t) || !ggml_is_contiguous(o->t) || !ggml_is_contiguous(w->t) ||
	    o->t->ne[0] != r->t->ne[0] || ggml_nelements(o->t) * r->t->ne[1] != ggml_nelements(r->t) ||
	    ggml_nelements(w->t) * r->t->ne[0] != ggml_nelements(r->t))
		return luaL_error(L, "hc_add: shapes do not match");
	args[0] = r->t;
	args[1] = o->t;
	args[2] = w->t;
	lgml_reserve(L, g, 1);
	t = ggml_custom_4d(g->ctx, GGML_TYPE_F32, r->t->ne[0], r->t->ne[1], r->t->ne[2], r->t->ne[3],
	    args, 3, hc_add_op, GGML_N_TASKS_MAX, NULL);
	return lgml_push_node(L, g, t, 3);
}

/*
 * hc_mean: d (T, E) = sum over h of x (T, HC, E) * sigmoid(g (T, HC, E)).
 * Elements of d split across the threads.
 */
static void
hc_mean_op(struct ggml_tensor *d, int ith, int nth, void *ud)
{
	const struct ggml_tensor *x = d->src[0], *g = d->src[1];
	int64_t E = d->ne[0], T = d->ne[1], HC = x->ne[1], n = E * T, i, h;
	int64_t per = (n + nth - 1) / nth, i0 = per * ith, i1 = i0 + per < n ? i0 + per : n;
	const float *xx = x->data, *gg = g->data;

	(void)ud;
	for (i = i0; i < i1; i++) {
		int64_t t = i / E, e = i % E;
		float s = 0;

		for (h = 0; h < HC; h++) {
			int64_t k = (t * HC + h) * E + e;

			s += xx[k] / (1.0f + expf(-gg[k]));
		}
		((float *)d->data)[i] = s;
	}
}

#ifdef LGML_HAVE_SPV
static void
hc_mean_setup(const struct ggml_tensor *d, void *push, uint32_t el[3])
{
	uint32_t *p = push;

	p[0] = (uint32_t)d->ne[0];
	p[1] = (uint32_t)d->src[0]->ne[1];
	p[2] = (uint32_t)d->ne[1];
	el[0] = p[0];
	el[1] = p[2];
	el[2] = 1;
}
#endif

/*** Mix the hyper-connection streams.
 * The result is the sum over the streams of x * sigmoid(gate). All f32
 * and contiguous.
 * @tparam graph g the graph
 * @tparam tensor x (T, HC, E) the normed streams
 * @tparam tensor gate (T, HC, E) the gate logits
 * @treturn tensor (T, E)
 * @function graph:hc_mean
 */
static int
g_hc_mean(lua_State *L)
{
	register_vk();
	struct graph *g = lgml_check_graph(L, 1);
	struct tensor *x = lgml_operand(L, g, 2);
	struct tensor *gate = lgml_operand(L, g, 3);
	struct ggml_tensor *args[2], *t;

	if (x->t->type != GGML_TYPE_F32 || gate->t->type != GGML_TYPE_F32 ||
	    !ggml_is_contiguous(x->t) || !ggml_is_contiguous(gate->t) || !ggml_are_same_shape(x->t, gate->t))
		return luaL_error(L, "hc_mean: shapes do not match");
	args[0] = x->t;
	args[1] = gate->t;
	lgml_reserve(L, g, 1);
	t = ggml_custom_4d(g->ctx, GGML_TYPE_F32, x->t->ne[0], x->t->ne[2], 1, 1, args, 2, hc_mean_op,
	    GGML_N_TASKS_MAX, NULL);
	return lgml_push_node(L, g, t, 2);
}

/*
 * rel_mask: d (H, M, S) f16 = mask (M, S) + tab (M, H, R) at the distance
 * clamp(qpos[i] - kpos[j], 0, R - 1) - sinks (M, H). Rows of d split across
 * the threads.
 */
static void
rel_mask_op(struct ggml_tensor *d, int ith, int nth, void *ud)
{
	const struct ggml_tensor *tab = d->src[0], *q = d->src[1], *k = d->src[2], *m = d->src[3];
	const float *sk = d->src[4]->data;
	int64_t S = d->ne[0], M = d->ne[1], H = d->ne[2], R = tab->ne[0], rows = M * H, row, j;
	int64_t per = (rows + nth - 1) / nth, r0 = per * ith, r1 = r0 + per < rows ? r0 + per : rows;
	const float *qq = q->data, *kk = k->data;

	(void)ud;
	for (row = r0; row < r1; row++) {
		int64_t h = row / M, i = row % M;
		const float *t = (const float *)tab->data + (i * H + h) * R;
		const ggml_fp16_t *mm = (const ggml_fp16_t *)m->data + i * S;
		ggml_fp16_t *dd = (ggml_fp16_t *)d->data + row * S;
		float sink = sk[i * H + h];

		for (j = 0; j < S; j++) {
			float dist = qq[i] - kk[j];

			dist = dist < 0 ? 0 : dist > (float)(R - 1) ? (float)(R - 1) : dist;
			dd[j] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(mm[j]) + t[(int64_t)dist] - sink);
		}
	}
}

#ifdef LGML_HAVE_SPV
static void
rel_mask_setup(const struct ggml_tensor *d, void *push, uint32_t el[3])
{
	uint32_t *p = push;

	p[0] = (uint32_t)d->ne[0];
	p[1] = (uint32_t)d->ne[1];
	p[2] = (uint32_t)d->ne[2];
	p[3] = (uint32_t)d->src[0]->ne[0];
	el[0] = p[0];
	el[1] = p[1] * p[2];
	el[2] = 1;
}
#endif

/*** Build the per-head attention mask of a bias by distance.
 * Element (h, i, j) of the result is mask[i][j] + tab[i][h][d] - sinks[i][h],
 * with d the distance qpos[i] - kpos[j] clamped to [0, R - 1].
 * @tparam graph g the graph
 * @tparam tensor tab f32 (M, H, R) contiguous bias by distance
 * @tparam tensor qpos f32 (M) query positions
 * @tparam tensor kpos f32 (S) cell positions
 * @tparam tensor mask f16 (M, S) contiguous mask
 * @tparam tensor sinks f32 (M, H) contiguous sink logits
 * @treturn tensor f16 (H, M, S)
 * @function graph:rel_mask
 */
static int
g_rel_mask(lua_State *L)
{
	register_vk();
	struct graph *g = lgml_check_graph(L, 1);
	struct tensor *tab = lgml_operand(L, g, 2);
	struct tensor *q = lgml_operand(L, g, 3);
	struct tensor *k = lgml_operand(L, g, 4);
	struct tensor *m = lgml_operand(L, g, 5);
	struct tensor *sk = lgml_operand(L, g, 6);
	struct ggml_tensor *args[5], *t;
	int64_t M = m->t->ne[1], S = m->t->ne[0], H = tab->t->ne[1];

	if (tab->t->type != GGML_TYPE_F32 || q->t->type != GGML_TYPE_F32 || k->t->type != GGML_TYPE_F32 ||
	    m->t->type != GGML_TYPE_F16 || !ggml_is_contiguous(tab->t) || !ggml_is_contiguous(q->t) ||
	    !ggml_is_contiguous(k->t) || !ggml_is_contiguous(m->t) || tab->t->ne[2] != M ||
	    ggml_nelements(q->t) != M || ggml_nelements(k->t) != S || ggml_nrows(m->t) != M ||
	    M * H > 65535 || S > INT32_MAX || sk->t->type != GGML_TYPE_F32 || !ggml_is_contiguous(sk->t) ||
	    ggml_nelements(sk->t) != M * H)
		return luaL_error(L, "rel_mask: shapes do not match");
	args[0] = tab->t;
	args[1] = q->t;
	args[2] = k->t;
	args[3] = m->t;
	args[4] = sk->t;
	lgml_reserve(L, g, 1);
	t = ggml_custom_4d(g->ctx, GGML_TYPE_F16, S, M, H, 1, args, 5, rel_mask_op, GGML_N_TASKS_MAX, NULL);
	return lgml_push_node(L, g, t, 3);
}

/*
 * The layout of ggml_custom_op_params in ggml-impl.h. The scalar params of
 * an op go in op_params after it, and userdata points at them.
 */
struct custom_params {
	ggml_custom_op_t	 fun;
	int			 n_tasks;
	void			*userdata;
};

/* Give node t the scalar params p, n floats, after the custom op params. */
static void
set_params(struct ggml_tensor *t, const float *p, int n)
{
	struct custom_params *cp = (struct custom_params *)t->op_params;
	float *slot = (float *)((char *)t->op_params + sizeof(*cp));

	memcpy(slot, p, n * sizeof(float));
	cp->userdata = slot;
}

/* The scalar params of node d. */
static const float *
params_of(const struct ggml_tensor *d)
{
	return (const float *)((const char *)d->op_params + sizeof(struct custom_params));
}

/* The most states that depth_mix takes. The shader has the same limit. */
#define DEPTH_MIX_MAX 32

/*
 * depth_mix: d (Q, T, E). The states of row t are blocks[t] (J - 1, E) and
 * rms_norm(cur[t]). Row (r, t) of d is their sum, weighted by the softmax
 * of their dot products with q[r] over sqrt(E). Rows split across threads.
 */
static void
depth_mix_op(struct ggml_tensor *d, int ith, int nth, void *ud)
{
	const struct ggml_tensor *b = d->src[0], *c = d->src[1], *q = d->src[2];
	int64_t E = d->ne[0], T = d->ne[1], Q = d->ne[2], J = b->ne[1] + 1, rows = T * Q, row, j, e;
	int64_t per = (rows + nth - 1) / nth, r0 = per * ith, r1 = r0 + per < rows ? r0 + per : rows;
	float eps = *(const float *)ud;

	for (row = r0; row < r1; row++) {
		int64_t r = row / T, t = row % T;
		const float *cc = (const float *)c->data + t * E;
		const float *qq = (const float *)q->data + r * E;
		const float *bb = (const float *)b->data + t * (J - 1) * E;
		float *dd = (float *)d->data + row * E;
		float w[DEPTH_MIX_MAX], ss = 0, rs, mx = -INFINITY, sum = 0;

		for (e = 0; e < E; e++)
			ss += cc[e] * cc[e];
		rs = 1.0f / sqrtf(ss / (float)E + eps);
		for (j = 0; j < J; j++) {
			float dot = 0;

			for (e = 0; e < E; e++)
				dot += (j < J - 1 ? bb[j * E + e] : cc[e] * rs) * qq[e];
			w[j] = dot / sqrtf((float)E);
			mx = w[j] > mx ? w[j] : mx;
		}
		for (j = 0; j < J; j++) {
			w[j] = expf(w[j] - mx);
			sum += w[j];
		}
		for (e = 0; e < E; e++) {
			float s = w[J - 1] * cc[e] * rs;

			for (j = 0; j < J - 1; j++)
				s += w[j] * bb[j * E + e];
			dd[e] = s / sum;
		}
	}
}

#ifdef LGML_HAVE_SPV
static void
depth_mix_setup(const struct ggml_tensor *d, void *push, uint32_t el[3])
{
	uint32_t *p = push;

	p[0] = (uint32_t)d->ne[0];
	p[1] = (uint32_t)d->ne[1];
	p[2] = (uint32_t)d->src[0]->ne[1] + 1;
	memcpy(&p[3], params_of(d), sizeof(float));
	el[0] = (uint32_t)(d->ne[1] * d->ne[2]);
	el[1] = 1;
	el[2] = 1;
}
#endif

/*** Mix states over the depth, one mix per query.
 * The states of row t are the rows of blocks[t] and rms_norm(cur[t]). Row
 * (r, t) of the result is their sum, weighted by the softmax of their dot
 * products with q[r] over sqrt(E). All f32 and contiguous.
 * @tparam graph g the graph
 * @tparam tensor blocks (T, J, E) the normed earlier states, J <= 31
 * @tparam tensor cur (T, E) the last state, not normed
 * @tparam tensor q (Q, E) the queries
 * @tparam[opt=1e-6] number eps the rms_norm eps of cur
 * @treturn tensor (Q, T, E)
 * @function graph:depth_mix
 */
static int
g_depth_mix(lua_State *L)
{
	register_vk();
	struct graph *g = lgml_check_graph(L, 1);
	struct tensor *b = lgml_operand(L, g, 2);
	struct tensor *c = lgml_operand(L, g, 3);
	struct tensor *q = lgml_operand(L, g, 4);
	float eps = (float)luaL_optnumber(L, 5, 1e-6);
	struct ggml_tensor *args[3], *t;
	int64_t E = c->t->ne[0], T = ggml_nrows(c->t), Q = ggml_nrows(q->t);

	if (b->t->type != GGML_TYPE_F32 || c->t->type != GGML_TYPE_F32 || q->t->type != GGML_TYPE_F32 ||
	    !ggml_is_contiguous(b->t) || !ggml_is_contiguous(c->t) || !ggml_is_contiguous(q->t) ||
	    b->t->ne[0] != E || q->t->ne[0] != E || b->t->ne[2] * b->t->ne[3] != T ||
	    b->t->ne[1] + 1 > DEPTH_MIX_MAX)
		return luaL_error(L, "depth_mix: shapes do not match");
	args[0] = b->t;
	args[1] = c->t;
	args[2] = q->t;
	lgml_reserve(L, g, 1);
	t = ggml_custom_4d(g->ctx, GGML_TYPE_F32, E, T, Q, 1, args, 3, depth_mix_op, GGML_N_TASKS_MAX, NULL);
	set_params(t, &eps, 1);
	return lgml_push_node(L, g, t, 3);
}

/* tanh that saturates for large |x| instead of exp overflow. */
static float
tanh_sat(float x)
{
	return 1.0f - 2.0f / (expf(2.0f * x) + 1.0f);
}

/*
 * situ: d (..., F) = beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb), with
 * g and u the two halves of each row of x (..., 2F). The params hold beta
 * and lb. Elements of d split across the threads.
 */
static void
situ_op(struct ggml_tensor *d, int ith, int nth, void *ud)
{
	const float *x = d->src[0]->data, *pr = ud;
	int64_t F = d->ne[0], n = ggml_nelements(d), i;
	int64_t per = (n + nth - 1) / nth, i0 = per * ith, i1 = i0 + per < n ? i0 + per : n;
	float beta = pr[0], lb = pr[1];

	for (i = i0; i < i1; i++) {
		int64_t row = i / F, f = i % F;
		float gt = x[row * 2 * F + f], up = x[row * 2 * F + F + f];

		((float *)d->data)[i] = beta * tanh_sat(gt / beta) / (1.0f + expf(-gt)) * lb * tanh_sat(up / lb);
	}
}

#ifdef LGML_HAVE_SPV
static void
situ_setup(const struct ggml_tensor *d, void *push, uint32_t el[3])
{
	uint32_t *p = push;

	p[0] = (uint32_t)d->ne[0];
	p[1] = (uint32_t)ggml_nelements(d);
	memcpy(&p[2], params_of(d), 2 * sizeof(float));
	el[0] = p[1];
	el[1] = 1;
	el[2] = 1;
}
#endif

/*** The SITU activation of gate and up halves.
 * Each row of x holds the gate g and then the up u, F values each. The
 * result is beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb). f32 and
 * contiguous.
 * @tparam graph g the graph
 * @tparam tensor x (..., 2F) the gate and up rows
 * @tparam number beta the gate beta
 * @tparam number lb the up beta
 * @treturn tensor (..., F)
 * @function graph:situ
 */
static int
g_situ(lua_State *L)
{
	register_vk();
	struct graph *g = lgml_check_graph(L, 1);
	struct tensor *x = lgml_operand(L, g, 2);
	float pr[2] = { (float)luaL_checknumber(L, 3), (float)luaL_checknumber(L, 4) };
	struct ggml_tensor *args[1], *t;

	if (x->t->type != GGML_TYPE_F32 || !ggml_is_contiguous(x->t) || x->t->ne[0] % 2 != 0 ||
	    ggml_nelements(x->t) / 2 > UINT32_MAX)
		return luaL_error(L, "situ: shapes do not match");
	args[0] = x->t;
	lgml_reserve(L, g, 1);
	t = ggml_custom_4d(g->ctx, GGML_TYPE_F32, x->t->ne[0] / 2, x->t->ne[1], x->t->ne[2], x->t->ne[3],
	    args, 1, situ_op, GGML_N_TASKS_MAX, NULL);
	set_params(t, pr, 2);
	return lgml_push_node(L, g, t, x->rank);
}

/*
 * loop_gate: d = cur - tanh(f) cur + tanh(a) msg, all (..., E). Elements
 * of d split across the threads.
 */
static void
loop_gate_op(struct ggml_tensor *d, int ith, int nth, void *ud)
{
	const float *a = d->src[0]->data, *f = d->src[1]->data, *c = d->src[2]->data, *m = d->src[3]->data;
	int64_t n = ggml_nelements(d), i;
	int64_t per = (n + nth - 1) / nth, i0 = per * ith, i1 = i0 + per < n ? i0 + per : n;

	(void)ud;
	for (i = i0; i < i1; i++)
		((float *)d->data)[i] = c[i] - tanh_sat(f[i]) * c[i] + tanh_sat(a[i]) * m[i];
}

#ifdef LGML_HAVE_SPV
static void
loop_gate_setup(const struct ggml_tensor *d, void *push, uint32_t el[3])
{
	uint32_t *p = push;

	p[0] = (uint32_t)ggml_nelements(d);
	el[0] = p[0];
	el[1] = 1;
	el[2] = 1;
}
#endif

/*** Gate a message into a state.
 * The result is cur - tanh(forget) cur + tanh(gain) msg. All f32,
 * contiguous and of one shape.
 * @tparam graph g the graph
 * @tparam tensor gain the gain logits
 * @tparam tensor forget the forget logits
 * @tparam tensor cur the state
 * @tparam tensor msg the message
 * @treturn tensor with the shape of cur
 * @function graph:loop_gate
 */
static int
g_loop_gate(lua_State *L)
{
	register_vk();
	struct graph *g = lgml_check_graph(L, 1);
	struct tensor *in[4];
	struct ggml_tensor *args[4], *t;
	int i;

	for (i = 0; i < 4; i++) {
		in[i] = lgml_operand(L, g, 2 + i);
		args[i] = in[i]->t;
		if (args[i]->type != GGML_TYPE_F32 || !ggml_is_contiguous(args[i]) ||
		    ggml_nelements(args[i]) != ggml_nelements(args[0]) || ggml_nelements(args[i]) > UINT32_MAX)
			return luaL_error(L, "loop_gate: shapes do not match");
	}
	lgml_reserve(L, g, 1);
	t = ggml_custom_4d(g->ctx, GGML_TYPE_F32, args[2]->ne[0], args[2]->ne[1], args[2]->ne[2], args[2]->ne[3],
	    args, 4, loop_gate_op, GGML_N_TASKS_MAX, NULL);
	return lgml_push_node(L, g, t, in[2]->rank);
}

/* The longest kernel that short_conv takes. The shader has the same limit. */
#define SHORT_CONV_MAX 8

/*
 * short_conv: d (T, C) is the causal conv of x (T, C) with w (C, K), after
 * the last K - 1 inputs in state (1, C, K - 1). It writes the last K - 1
 * inputs back to state. Channels split across the threads.
 */
static void
short_conv_op(struct ggml_tensor *d, int ith, int nth, void *ud)
{
	const struct ggml_tensor *x = d->src[0], *st = d->src[1], *w = d->src[2];
	int64_t C = d->ne[0], T = d->ne[1], K = w->ne[0], c, t, k;
	int64_t per = (C + nth - 1) / nth, c0 = per * ith, c1 = c0 + per < C ? c0 + per : C;

	(void)ud;
	for (c = c0; c < c1; c++) {
		float win[SHORT_CONV_MAX], *s = (float *)st->data + c * (K - 1);
		const float *ww = (const float *)w->data + c * K;

		for (k = 0; k < K - 1; k++)
			win[k] = s[k];
		for (t = 0; t < T; t++) {
			float y = 0;

			win[K - 1] = ((const float *)x->data)[t * C + c];
			for (k = 0; k < K; k++)
				y += ww[k] * win[k];
			((float *)d->data)[t * C + c] = y;
			for (k = 0; k < K - 1; k++)
				win[k] = win[k + 1];
		}
		for (k = 0; k < K - 1; k++)
			s[k] = win[k];
	}
}

#ifdef LGML_HAVE_SPV
static void
short_conv_setup(const struct ggml_tensor *d, void *push, uint32_t el[3])
{
	uint32_t *p = push;

	p[0] = (uint32_t)d->ne[0];
	p[1] = (uint32_t)d->ne[1];
	p[2] = (uint32_t)d->src[2]->ne[0];
	el[0] = p[0];
	el[1] = 1;
	el[2] = 1;
}
#endif

/*** Causal short conv with a state.
 * Row t of the result is the sum over k of w[c][k] times the input k - K + 1
 * steps before t, for each channel c. The inputs before x come from state,
 * and the op writes the last K - 1 inputs back to state. All f32 and
 * contiguous.
 * @tparam graph g the graph
 * @tparam tensor x (T, C) the inputs
 * @tparam tensor state (1, C, K - 1) the earlier inputs; the op changes it
 * @tparam tensor w (C, K) the weights, K <= 8
 * @treturn tensor (T, C)
 * @function graph:short_conv
 */
static int
g_short_conv(lua_State *L)
{
	register_vk();
	struct graph *g = lgml_check_graph(L, 1);
	struct tensor *x = lgml_operand(L, g, 2);
	struct tensor *st = lgml_operand(L, g, 3);
	struct tensor *w = lgml_operand(L, g, 4);
	struct ggml_tensor *args[3], *t;
	int64_t C = x->t->ne[0], K = w->t->ne[0];

	if (x->t->type != GGML_TYPE_F32 || st->t->type != GGML_TYPE_F32 || w->t->type != GGML_TYPE_F32 ||
	    !ggml_is_contiguous(x->t) || !ggml_is_contiguous(st->t) || !ggml_is_contiguous(w->t) ||
	    K < 2 || K > SHORT_CONV_MAX || w->t->ne[1] != C || st->t->ne[0] != K - 1 || st->t->ne[1] != C ||
	    ggml_nelements(st->t) != C * (K - 1))
		return luaL_error(L, "short_conv: shapes do not match");
	args[0] = x->t;
	args[1] = st->t;
	args[2] = w->t;
	lgml_reserve(L, g, 1);
	t = ggml_custom_4d(g->ctx, GGML_TYPE_F32, C, ggml_nrows(x->t), 1, 1, args, 3, short_conv_op,
	    GGML_N_TASKS_MAX, NULL);
	return lgml_push_node(L, g, t, 2);
}

static const luaL_Reg ops[] = {
	{ "hc_add", g_hc_add },
	{ "hc_mean", g_hc_mean },
	{ "rel_mask", g_rel_mask },
	{ "depth_mix", g_depth_mix },
	{ "situ", g_situ },
	{ "loop_gate", g_loop_gate },
	{ "short_conv", g_short_conv },
	{ NULL, NULL }
};

/*
 * Give the shaders to the Vulkan backend when it takes them, once. It
 * starts Vulkan, so it waits for the first use: a process that only
 * loads the module (a server, a fake worker) stays fast.
 */
static int
register_vk(void)
{
#ifdef LGML_HAVE_SPV
	static int done;
	ggml_backend_reg_t reg;
	vk_register_fn fn;
	struct ggml_vk_custom_op op;
	void *addr;

	if (done)
		return vk_fused;
	done = 1;
	reg = ggml_backend_reg_by_name("Vulkan");
	if (reg == NULL)
		return 0;
	addr = ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_register_custom");
	if (addr == NULL)
		return 0;
	memcpy(&fn, &addr, sizeof(fn));
	memset(&op, 0, sizeof(op));
	op.push_size = 3 * sizeof(uint32_t);
	op.wg_denoms[0] = 256;
	op.wg_denoms[1] = 1;
	op.wg_denoms[2] = 1;
	op.spv = hc_add_spv;
	op.spv_size = sizeof(hc_add_spv);
	op.setup = hc_add_setup;
	fn(hc_add_op, &op);
	op.spv = hc_mean_spv;
	op.spv_size = sizeof(hc_mean_spv);
	op.setup = hc_mean_setup;
	fn(hc_mean_op, &op);
	op.push_size = 4 * sizeof(uint32_t);
	op.spv = rel_mask_spv;
	op.spv_size = sizeof(rel_mask_spv);
	op.setup = rel_mask_setup;
	fn(rel_mask_op, &op);
	op.spv = situ_spv;
	op.spv_size = sizeof(situ_spv);
	op.setup = situ_setup;
	fn(situ_op, &op);
	op.push_size = 1 * sizeof(uint32_t);
	op.spv = loop_gate_spv;
	op.spv_size = sizeof(loop_gate_spv);
	op.setup = loop_gate_setup;
	fn(loop_gate_op, &op);
	op.push_size = 3 * sizeof(uint32_t);
	op.spv = short_conv_spv;
	op.spv_size = sizeof(short_conv_spv);
	op.setup = short_conv_setup;
	fn(short_conv_op, &op);
	/* One workgroup per row. */
	op.push_size = 4 * sizeof(uint32_t);
	op.wg_denoms[0] = 1;
	op.spv = depth_mix_spv;
	op.spv_size = sizeof(depth_mix_spv);
	op.setup = depth_mix_setup;
	fn(depth_mix_op, &op);
	vk_fused = 1;
#endif
	return vk_fused;
}

/*
 * The Vulkan buffer type of pinned host memory that ops on the device read
 * in place, over PCIe; NULL when ggml lacks the lgml patch.
 */
ggml_backend_buffer_type_t
lgml_host_read_buft(void)
{
	ggml_backend_reg_t reg = ggml_backend_reg_by_name("Vulkan");
	ggml_backend_buffer_type_t (*fn)(void);
	void *addr = reg != NULL ?
	    ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_host_read_buffer_type") : NULL;

	if (addr == NULL)
		return NULL;
	memcpy(&fn, &addr, sizeof(fn));
	return fn();
}

/*** Whether Vulkan devices can read host memory in place: tensors from
 * `backend:tensor` with `host_read`.
 * @treturn boolean
 * @function vk_host_read
 */
static int
l_vk_host_read(lua_State *L)
{
	lua_pushboolean(L, lgml_host_read_buft() != NULL);
	return 1;
}

/*** Whether the Vulkan backend runs the fused ops on the device; without
 * it a fused op on a GPU graph runs on the CPU. The first call gives
 * Vulkan the shaders.
 * @treturn boolean
 * @function vk_fused
 */
static int
l_vk_fused(lua_State *L)
{
	lua_pushboolean(L, register_vk());
	return 1;
}

void
lgml_open_ops_fused(lua_State *L)
{
	lgml_graph_ops(L, ops);
	lua_pushcfunction(L, l_vk_host_read);
	lua_setfield(L, -2, "vk_host_read");
	lua_pushcfunction(L, l_vk_fused);
	lua_setfield(L, -2, "vk_fused");
}

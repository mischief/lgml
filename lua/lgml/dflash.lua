--- DSpark draft models (gguf arch dflash with a Markov head), for
-- speculative decoding with an Inkling 2 target.
-- The draft has three dense layers and no embedding or output head: it
-- uses the target's. Each target pass injects features of its rows into
-- the draft cache: the inputs of some target layer visits and the final
-- normed state. A draft step runs one block [last token, mask ...]
-- without a causal mask over the draft cache and the block. A Markov
-- head adds a bias to the logits of each block position from the token
-- before it, and the block keeps the argmax of each position.
-- @module lgml.dflash
local lgml = require("lgml")

local M = {}

-- Rows of the ring that keeps the Markov context state by position. A
-- pass writes at most this many rows less a block.
local FRNN_RING = 4096 + 64

--- Load a draft for a target.
-- @param target an Inkling 2 model from `lgml.transformer.load`
-- @tparam string path the draft gguf
-- @treturn table the draft
-- @raise on a draft that does not fit the target
function M.load(target, path)
	local info = assert(lgml.gguf(path))
	local meta = info.meta
	if meta["general.architecture"] ~= "dflash" then
		error("dflash: " .. path .. " is not a dflash gguf")
	end
	local function k(s, def)
		local v = meta["dflash." .. s]
		if v == nil then
			return def
		end
		return v
	end
	local thp = target.hp
	local d = {
		target = target, n_layer = k("block_count"), E = k("embedding_length"), H = k("attention.head_count"),
		Hkv = k("attention.head_count_kv"), D = k("attention.key_length"), eps = k("attention.layer_norm_rms_epsilon"),
		base = k("rope.freq_base", 10000), n_swa = k("attention.sliding_window", 0),
		block = k("block_size"), softcap = k("final_logit_softcapping", 0),
		targets = k("target_layers"),
	}
	if d.E ~= thp.n_embd then
		error("dflash: the draft width differs from the target's")
	end
	if not k("has_markov_context", false) or k("sample_from_anchor", true) or k("has_confidence_head", false) then
		error("dflash: only DSpark drafts with a Markov context and a bonus anchor are supported")
	end
	for _, id in ipairs(d.targets) do
		if id < 1 or id > thp.n_layer then
			error(("dflash: target layer %d is outside the target"):format(id))
		end
	end
	local pat = k("attention.sliding_window_pattern")
	local be = target.be
	local w = assert(be:load(path))
	d.w = w
	local function get(name)
		return assert(w:get(name), name)
	end
	-- Feature weights: one per target layer.
	local function weights(name)
		local v = get(name):get()
		assert(#v == #d.targets, name .. ": one weight per target layer")
		return v
	end
	d.markov_mix = weights("markov_ctx_mix.weight")
	d.markov_norm = get("markov_ctx_norm.weight")
	d.w1 = get("markov_w1.weight")
	d.w2 = get("markov_w2.weight")
	d.w2_b = w:get("markov_w2.bias")
	d.joint = get("joint_proj.weight")
	d.joint_b = get("joint_proj.bias")
	d.rank = d.w1:shape()[2]
	d.mask_embd = get("mask_embd.weight")
	d.out_norm = get("output_norm.weight")
	d.tok_norm = get("token_embd_norm.weight")
	d.layers = {}
	for i = 0, d.n_layer - 1 do
		local p = "blk." .. i .. "."
		d.layers[i + 1] = {
			swa = type(pat) == "table" and (pat[i + 1] == true or pat[i + 1] == 1) and d.n_swa > 0,
			attn_norm = get(p .. "attn_norm.weight"),
			wq = get(p .. "attn_q.weight"), wk = get(p .. "attn_k.weight"), wv = get(p .. "attn_v.weight"),
			wo = get(p .. "attn_output.weight"),
			q_norm = get(p .. "attn_q_norm.weight"), k_norm = get(p .. "attn_k_norm.weight"),
			ffn_norm = get(p .. "ffn_norm.weight"),
			gate = get(p .. "ffn_gate.weight"), up = get(p .. "ffn_up.weight"), down = get(p .. "ffn_down.weight"),
			mix = weights(p .. "ctx_mix.weight"), ctx_norm = get(p .. "ctx_norm.weight"),
			wk_ctx = get(p .. "attn_k_ctx.weight"), wv_ctx = get(p .. "attn_v_ctx.weight"),
			k_ctx_norm = get(p .. "attn_k_ctx_norm.weight"),
		}
	end
	return d
end

--- Free the draft weights.
-- @tparam table d the draft
function M.close(d)
	if d.w then
		d.w:close()
		d.w = nil
	end
end

--- The device bytes of the draft cache of one sequence.
-- @tparam table d the draft
-- @tparam string tk the key type
-- @tparam string tv the value type
-- @treturn integer bytes per position
-- @treturn integer bytes that do not grow with the context
function M.cache_bytes(d, tk, tv)
	local w = d.Hkv * d.D
	return d.n_layer * (lgml.row_size(tk, w) + lgml.row_size(tv, w)), FRNN_RING * 4 * d.E
end

-- The first rows of a draft cache; it doubles as positions need more.
local FIRST_ROWS = 4096

--- Add the draft cache to a target cache: keys and values of each draft
-- layer by position, in the types of the target cache, and the ring of
-- Markov context states.
-- @tparam table d the draft
-- @tparam table c the target cache
function M.add_cache(d, c)
	local be = d.target.be
	local src = c.pool or c
	local dc = { k = {}, v = {}, valid = 0, tk = src.type_k or "f16", tv = src.type_v or "f16",
		cap = math.min(c.n_ctx, FIRST_ROWS) }
	for l = 1, d.n_layer do
		dc.k[l] = be:tensor(dc.tk, { dc.cap, d.Hkv * d.D })
		dc.v[l] = be:tensor(dc.tv, { dc.cap, d.Hkv * d.D })
		dc.k[l]:zero()
		dc.v[l]:zero()
	end
	dc.frnn = be:tensor("f32", { FRNN_RING, d.E })
	c.dflash = dc
end

--- Give the draft cache of c room for rows positions. A grow drops the
-- cached graphs of c, which hold the old tensors.
-- @tparam table d the draft
-- @tparam table c the target cache
-- @tparam integer rows the positions
-- @treturn boolean true when the cache grew
function M.grow(d, c, rows)
	local dc = c.dflash
	if rows <= dc.cap then
		return false
	end
	local cap = math.min(c.n_ctx, math.max(2 * dc.cap, (rows + 255) // 256 * 256))
	local be = d.target.be
	local g = be:graph()
	local nodes, old = {}, {}
	for _, list in ipairs({ dc.k, dc.v }) do
		for l, t in ipairs(list) do
			local w = t:shape()[2]
			local new = be:tensor(t:type(), { cap, w })
			new:zero()
			nodes[#nodes + 1] = g:cpy(t, g:view(new, { dc.cap, w }, { new:strides()[1] }, 0))
			old[#old + 1] = t
			list[l] = new
		end
	end
	g:compute(table.unpack(nodes))
	g:close()
	for _, t in ipairs(old) do
		t:close()
	end
	dc.cap = cap
	require("lgml.replay").drop(c, "detach")
	return true
end

--- Add the inputs of the injection to the inputs of a target pass.
-- @tparam table d the draft
-- @tparam table inp the pass inputs
-- @tparam integer n the rows
function M.leaves(d, inp, n)
	assert(n + d.block < FRNN_RING, "dflash: the pass is longer than the context state ring")
	local be = d.target.be
	inp.dpos = be:tensor("i32", { n })
	inp.dring = be:tensor("i32", { n })
end

--- Set the injection inputs of a target pass, and count the positions
-- that the draft cache holds from 0 on.
-- @tparam table inp the pass inputs
-- @tparam table cache the target cache
function M.pass(inp, cache)
	local n, n_past = inp.n, inp.n_past
	local pos, ring = {}, {}
	for i = 1, n do
		pos[i] = n_past + i - 1
		ring[i] = (n_past + i - 1) % FRNN_RING
	end
	inp.dpos:set(pos)
	inp.dring:set(ring)
	local dc = cache.dflash
	if n_past <= dc.valid then
		dc.valid = math.max(dc.valid, n_past + n)
	end
end

-- The weighted sum of the features, normed.
local function feature_mix(g, d, feats, wts, norm)
	local m
	for i, f in ipairs(feats) do
		local t = g:scale(f, wts[i])
		m = m and g:add(m, t) or t
	end
	return g:mul(g:rms_norm(m, d.eps), norm)
end

--- Inject the features of a target pass into the draft cache. The
-- graph writes keys, values and context states at the pass positions.
-- @tparam table d the draft
-- @param g the target graph
-- @tparam table inp the pass inputs
-- @tparam table taps the target taps, with `l_out-v` for each visit v
-- @param h_all the final normed state of every row (n, E)
function M.inject(d, g, inp, taps, h_all)
	local dc = inp.cache.dflash
	local n = inp.n
	local feats = {}
	for i, id in ipairs(d.targets) do
		-- Target layer id (from 0) means the input of visit id; the visit
		-- count means the final state.
		feats[i] = id == d.target.hp.n_layer and h_all or assert(taps["l_out-" .. (id - 1)])
	end
	local w = d.Hkv * d.D
	for l, L in ipairs(d.layers) do
		local m = feature_mix(g, d, feats, L.mix, L.ctx_norm)
		local kc = g:reshape(g:mul_mat(L.wk_ctx, m), { n, d.Hkv, d.D })
		kc = g:mul(g:rms_norm(kc, d.eps), L.k_ctx_norm)
		kc = g:rope(kc, inp.dpos, { mode = "neox", base = d.base })
		g:expand(g:set_rows(dc.k[l], g:reshape(kc, { n, w }), inp.dpos))
		g:expand(g:set_rows(dc.v[l], g:mul_mat(L.wv_ctx, m), inp.dpos))
	end
	local f = feature_mix(g, d, feats, d.markov_mix, d.markov_norm)
	g:expand(g:set_rows(dc.frnn, f, inp.dring))
end

-- One draft layer over the block x (B, E) at positions pos.
local function layer(g, d, L, dc, l, x, pos, pos0, B)
	local H, Hkv, D = d.H, d.Hkv, d.D
	local h = g:mul(g:rms_norm(x, d.eps), L.attn_norm)
	local q = g:reshape(g:mul_mat(L.wq, h), { B, H, D })
	local k = g:reshape(g:mul_mat(L.wk, h), { B, Hkv, D })
	local v = g:mul_mat(L.wv, h)
	q = g:rope(g:mul(g:rms_norm(q, d.eps), L.q_norm), pos, { mode = "neox", base = d.base })
	k = g:rope(g:mul(g:rms_norm(k, d.eps), L.k_norm), pos, { mode = "neox", base = d.base })
	-- The block keys go in the cache after the context; a later target
	-- pass writes over them.
	local kw = g:set_rows(dc.k[l], g:reshape(k, { B, Hkv * D }), pos)
	local vw = g:set_rows(dc.v[l], v, pos)
	local lo = L.swa and math.max(0, pos0 - (d.n_swa - 1)) or 0
	local span = pos0 + B - lo
	local rk, rv = lgml.row_size(dc.tk, Hkv * D), lgml.row_size(dc.tv, Hkv * D)
	local kv = g:permute(g:view(kw, { span, Hkv, D }, { rk, lgml.row_size(dc.tk, D) }, lo * rk), { 2, 1, 3 })
	local vv = g:permute(g:view(vw, { span, Hkv, D }, { rv, lgml.row_size(dc.tv, D) }, lo * rv), { 2, 1, 3 })
	local o = g:flash_attn(g:permute(q, { 2, 1, 3 }), kv, vv, nil, 1 / math.sqrt(D))
	x = g:add(x, g:mul_mat(L.wo, g:reshape(g:cont(o), { B, H * D })))
	h = g:mul(g:rms_norm(x, d.eps), L.ffn_norm)
	local y = g:mul(g:silu(g:mul_mat(L.gate, h)), g:mul_mat(L.up, h))
	return g:add(x, g:mul_mat(L.down, y))
end

--- Draft up to block - 1 tokens after the last token.
-- The draft cache must hold positions [0, pos0).
-- @tparam table d the draft
-- @tparam table cache the target cache
-- @tparam integer last the last token, at position pos0
-- @tparam integer pos0 its position
-- @tparam integer k the most tokens to draft
-- @treturn {integer,...} the drafted tokens
function M.draft(d, cache, last, pos0, k)
	local dc = cache.dflash
	local B = math.min(k, d.block - 1) + 1
	if B < 2 or pos0 < 1 or dc.valid < pos0 or pos0 + B > cache.n_ctx then
		return {}
	end
	M.grow(d, cache, pos0 + B)
	local t = d.target
	local be, E, R = t.be, d.E, d.rank
	local g <close> = be:graph()
	local ids = be:tensor("i32", { 1 }, { last })
	local p = {}
	for i = 1, B do
		p[i] = pos0 + i - 1
	end
	local pos = be:tensor("i32", { B }, p)
	-- The block: the normed anchor embedding, then the mask rows.
	local x = g:mul(g:rms_norm(g:get_rows(t.tok_embd, ids), d.eps), d.tok_norm)
	local mi = {}
	for i = 1, B - 1 do
		mi[i] = i - 1
	end
	local midx = be:tensor("i32", { B - 1 }, mi)
	x = g:concat(x, g:get_rows(d.mask_embd, midx), 1)
	for l, L in ipairs(d.layers) do
		x = layer(g, d, L, dc, l, x, pos, pos0, B)
	end
	local h = g:mul(g:rms_norm(x, d.eps), d.out_norm)
	local nv = d.w2:shape()[1]
	local logits = g:mul_mat(t.output, h)
	local rs = logits:strides()[1]
	local ring = (pos0 - 1) % FRNN_RING
	local f4 = lgml.row_size("f32", E)
	local frnn = g:view(dc.frnn, { 1, E }, { f4 }, ring * f4)
	local state = be:tensor("f32", { 1, R }, nil)
	state:zero()
	local st = state
	local prev = ids
	local out = {}
	for i = 2, B do
		local w1p = g:get_rows(d.w1, prev)
		local hi = g:view(h, { 1, E }, { f4 }, (i - 1) * f4)
		local joint = g:concat(g:concat(g:concat(st, w1p, 2), hi, 2), frnn, 2)
		joint = g:add(g:mul_mat(d.joint, joint), d.joint_b)
		local function chunk(c)
			return g:view(joint, { 1, R }, { lgml.row_size("f32", 3 * R) }, c * R * 4)
		end
		local gate, cand = g:sigmoid(chunk(0)), g:tanh(chunk(1))
		st = g:add(cand, g:mul(gate, g:sub(st, cand)))
		local bias = g:mul_mat(d.w2, g:tanh(chunk(2)))
		if d.w2_b then
			bias = g:add(bias, d.w2_b)
		end
		local col = g:add(g:view(logits, { 1, nv }, { rs }, (i - 1) * rs), bias)
		if d.softcap > 0 then
			col = g:scale(g:tanh(g:scale(col, 1 / d.softcap)), d.softcap)
		end
		prev = g:argmax(col)
		out[i - 1] = prev
	end
	g:compute(table.unpack(out))
	local toks = {}
	for i, n in ipairs(out) do
		toks[i] = n:get()[1]
	end
	state:close()
	ids:close()
	pos:close()
	midx:close()
	return toks
end

--- A drafter for `lgml.spec`: DSpark guesses, then prompt lookup when
-- the draft cache lacks the context.
-- @tparam table d the draft
-- @tparam[opt] table opts the options of `lgml.spec.lookup`
-- @treturn table the drafter
function M.drafter(d, opts)
	local spec = require("lgml.spec")
	local lookup = spec.lookup(opts or {})
	local dr = { drafted = 0 }
	function dr.draft(_, ctx, k)
		local seq = ctx.seq
		local last = seq[#seq]
		local out = {}
		if math.type(last) == "integer" and ctx.cache.dflash then
			out = M.draft(d, ctx.cache, last, #seq - 1, k)
		end
		if #out == 0 then
			return lookup:draft(ctx, k)
		end
		dr.drafted = dr.drafted + 1
		return out
	end
	return dr
end

return M

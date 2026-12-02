-- The MoE, state-space, conv and mask ops on the CPU backend. Output is TAP.
local lgml = require("lgml")

local n = 0
local failed = false
local function ok(cond, name)
	n = n + 1
	print((cond and "ok " or "not ok ") .. n .. " - " .. name)
	if not cond then
		failed = true
	end
end

local function near(got, want, name, tol)
	if got == nil then
		n = n + 1
		print("ok " .. n .. " - " .. name .. " # SKIP op not supported on this backend")
		return
	end
	local good = #got == #want
	for i = 1, #want do
		if not good or math.abs(got[i] - want[i]) > (tol or 1e-4) then
			good = false
			break
		end
	end
	if not good then
		io.stderr:write(name, ": got {", table.concat(got, ", "), "}\n")
	end
	ok(good, name)
end

local be <close> = assert(lgml.backend(os.getenv("LGML_DEVICE") or "CPU"))
local function f32(shape, v)
	return be:tensor("f32", shape, v)
end

-- Compute a one-output graph and return the values and shape, or nil
-- when the backend lacks the op.
local function run(fn)
	local g <close> = be:graph()
	local r = fn(g)
	local good, err = pcall(g.compute, g, r)
	if not good then
		if tostring(err):find("not supported", 1, true) then
			io.stderr:write(tostring(err), "\n")
			return nil
		end
		error(err, 0)
	end
	return r:get(), r:shape()
end

local function silu(x)
	return x / (1 + math.exp(-x))
end

do
	local a <close> = f32({ 4 }, { 0.5, 1, 2, 4 })
	near(run(function(g) return g:log(a) end),
	    { math.log(0.5), 0, math.log(2), math.log(4) }, "log")
end

do
	local a <close> = f32({ 4 }, { -1, 0, 0.5, 3 })
	near(run(function(g) return g:step(a) end), { 0, 0, 1, 1 }, "step")
	near(run(function(g) return g:softplus(a) end),
	    { math.log(1 + math.exp(-1)), math.log(2), math.log(1 + math.exp(0.5)),
	    math.log(1 + math.exp(3)) }, "softplus")
	near(run(function(g) return g:expm1(a) end),
	    { math.exp(-1) - 1, 0, math.exp(0.5) - 1, math.exp(3) - 1 }, "expm1")
end

do
	local a <close> = f32({ 2, 3 }, { 1, 2, 3, 4, 5, 6 })
	near(run(function(g) return g:cumsum(a) end), { 1, 3, 6, 4, 9, 15 }, "cumsum by row")
end

do
	-- Each row is [x | gate].
	local a <close> = f32({ 2, 4 }, { 1, -2, 3, 4, 0.5, 2, -1, 1 })
	local want = { silu(1) * 3, silu(-2) * 4, silu(0.5) * -1, silu(2) * 1 }
	local got, shape = run(function(g) return g:swiglu(a) end)
	near(got, want, "swiglu")
	near(shape, { 2, 2 }, "swiglu shape")
	local x <close> = f32({ 2 }, { 1, -2 })
	local gate <close> = f32({ 2 }, { 3, 4 })
	near(run(function(g) return g:swiglu_split(x, gate) end), { silu(1) * 3, silu(-2) * 4 },
	    "swiglu_split")
	local ge = run(function(g) return g:geglu_split(x, gate) end)
	local gl = run(function(g) return g:mul(g:gelu(x), gate) end)
	near(ge, gl, "geglu_split matches gelu * gate", 1e-3)
	local function quick(v)
		return v / (1 + math.exp(-1.702 * v))
	end
	near(run(function(g) return g:geglu_quick_split(x, gate) end), { quick(1) * 3, quick(-2) * 4 },
	    "geglu_quick_split", 1e-3)
	ok(not pcall(function() return run(function(g) return g:swiglu(f32({ 3 })) end) end),
	    "swiglu odd width is an error")
end

do
	local a <close> = f32({ 2, 2 }, { 3, 4, 0, 2 })
	near(run(function(g) return g:l2_norm(a, 0) end), { 0.6, 0.8, 0, 1 }, "l2_norm")
end

do
	-- (C=2, H=1, W=2), one group: normalize all four values together.
	local a <close> = f32({ 2, 1, 2 }, { 1, 2, 3, 4 })
	local m, var = 2.5, 1.25
	local want = {}
	for i, v in ipairs({ 1, 2, 3, 4 }) do
		want[i] = (v - m) / math.sqrt(var + 1e-5)
	end
	near(run(function(g) return g:group_norm(a, 1, 1e-5) end), want, "group_norm one group")
	-- Two groups: each channel alone.
	local s = 1 / math.sqrt(0.25 + 1e-5) * 0.5
	near(run(function(g) return g:group_norm(a, 2, 1e-5) end), { -s, s, -s, s },
	    "group_norm per channel")
end

do
	local a <close> = f32({ 2, 4 }, { 0.3, 0.1, 0.4, 0.2, 5, 7, 6, 8 })
	near(run(function(g) return g:argsort(a) end), { 1, 3, 0, 2, 0, 2, 1, 3 }, "argsort asc")
	near(run(function(g) return g:argsort(a, "desc") end), { 2, 0, 3, 1, 3, 1, 2, 0 },
	    "argsort desc")
	local got, shape = run(function(g) return g:cont(g:argsort_top_k(a, 2)) end)
	near(got, { 2, 0, 3, 1 }, "argsort_top_k values")
	near(shape, { 2, 2 }, "argsort_top_k shape")
end

do
	-- 3 experts, each (M=2, K=2): expert e is (e+1) * identity.
	local w <close> = f32({ 3, 2, 2 }, { 1, 0, 0, 1, 2, 0, 0, 2, 3, 0, 0, 3 })
	-- T=2 tokens, U=1: one input row each.
	local x <close> = f32({ 2, 1, 2 }, { 1, 2, 10, 20 })
	local ids <close> = be:tensor("i32", { 2, 2 }, { 0, 2, 1, 1 })
	local got, shape = run(function(g) return g:mul_mat_id(w, x, ids) end)
	near(shape, { 2, 2, 2 }, "mul_mat_id shape")
	near(got, { 1, 2, 3, 6, 20, 40, 20, 40 }, "mul_mat_id picks experts")
	local b <close> = f32({ 3, 2 }, { 0, 0, 100, 100, 1000, 1000 })
	near(run(function(g) return g:add_id(g:mul_mat_id(w, x, ids), b, ids) end),
	    { 1, 2, 1003, 1006, 120, 140, 120, 140 }, "add_id adds per-expert bias")
	local bad <close> = be:tensor("i32", { 3, 2 })
	ok(not pcall(function() return run(function(g) return g:mul_mat_id(w, x, bad) end) end),
	    "mul_mat_id ids count mismatch is an error")
end

do
	-- S=1, D=2, d_conv=2, T=3: out[t, d] = x[d, t] * w[d, 1] + x[d, t + 1] * w[d, 2].
	local x <close> = f32({ 1, 2, 4 }, { 1, 2, 3, 4, 10, 20, 30, 40 })
	local w <close> = f32({ 2, 2 }, { 1, 1, 2, -1 })
	local got, shape = run(function(g) return g:ssm_conv(x, w) end)
	near(shape, { 1, 3, 2 }, "ssm_conv shape")
	near(got, { 3, 0, 5, 10, 7, 20 }, "ssm_conv values")
end

do
	-- One head, S=2, one token. Zero state, gate 0 (decay 1), beta 1:
	-- the new state is k v^T, so the output is v * (k . q) / sqrt(S).
	local q <close> = f32({ 1, 1, 1, 2 }, { 1, 0 })
	local k <close> = f32({ 1, 1, 1, 2 }, { 1, 0 })
	local v <close> = f32({ 1, 1, 1, 2 }, { 3, 5 })
	local gate <close> = f32({ 1, 1, 1, 1 }, { 0 })
	local beta <close> = f32({ 1, 1, 1, 1 }, { 1 })
	local st <close> = f32({ 1, 1, 2, 2 }, { 0, 0, 0, 0 })
	local got, shape = run(function(g) return g:gated_delta_net(q, k, v, gate, beta, st) end)
	near(shape, { 3, 2 }, "gated_delta_net shape")
	near(got and { got[1], got[2] }, { 3 / math.sqrt(2), 5 / math.sqrt(2) }, "gated_delta_net output")
end

do
	local a <close> = f32({ 2, 2 }, { 1, 2, 3, 4 })
	local got, shape = run(function(g) return g:pad(a, { { 1, 0 }, { 0, 2 } }) end)
	near(shape, { 3, 4 }, "pad shape")
	near(got, { 0, 0, 0, 0, 1, 2, 0, 0, 3, 4, 0, 0 }, "pad values")
end

do
	local a <close> = f32({ 1, 1, 2, 2 }, { 1, 2, 3, 4 })
	local got, shape = run(function(g) return g:upscale(a, 2) end)
	near(shape, { 1, 1, 4, 4 }, "upscale shape")
	near(got, { 1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4 }, "upscale nearest")
end

do
	-- 2x2 kernel of ones over a 3x3 input: sums of each 2x2 window.
	local w <close> = be:tensor("f16", { 1, 1, 2, 2 }, { 1, 1, 1, 1 })
	local x <close> = f32({ 1, 1, 3, 3 }, { 1, 2, 3, 4, 5, 6, 7, 8, 9 })
	local got, shape = run(function(g) return g:conv2d(w, x) end)
	near(shape, { 1, 1, 2, 2 }, "conv2d shape")
	near(got, { 12, 16, 24, 28 }, "conv2d values")
	local p = run(function(g) return g:conv2d(w, x, 2, 1) end)
	near(p, { 1, 5, 11, 28 }, "conv2d stride 2 pad 1")
	local wf <close> = f32({ 1, 1, 2, 2 }, { 1, 1, 1, 1 })
	near(run(function(g) return g:conv2d(wf, x, 1, 0, 1, true) end), { 12, 16, 24, 28 },
	    "conv2d direct")
	near(run(function(g) return g:conv2d(wf, x, 2, 1, 1, true) end), { 1, 5, 11, 28 },
	    "conv2d direct stride 2 pad 1")
end

do
	-- 4x6 input, 2x2 pools: two rows of three.
	local v = {}
	for i = 1, 24 do
		v[i] = i
	end
	local x <close> = f32({ 1, 1, 4, 6 }, v)
	local got, shape = run(function(g) return g:pool2d(x, 2) end)
	near(shape, { 1, 1, 2, 3 }, "pool2d shape")
	near(got, { 4.5, 6.5, 8.5, 16.5, 18.5, 20.5 }, "pool2d avg")
	near(run(function(g) return g:pool2d(x, 2, "max") end), { 8, 10, 12, 20, 22, 24 }, "pool2d max")
	ok(not pcall(function() return run(function(g) return g:pool2d(x, 5) end) end),
	    "pool2d kernel larger than the input is an error")
	local w <close> = be:tensor("f16", { 2, 3 }, { 1, 2, 3, 4, 5, 6 })
	local b <close> = f32({ 1, 3 }, { 1, 1, 1 })
	near(run(function(g) return g:mul_mat(w, b, true) end), { 6, 15 }, "mul_mat with f32 sums")
end

do
	-- The cpy is not on the path to the output; expand makes compute run it.
	local a <close> = f32({ 2 }, { 3, 4 })
	local c <close> = f32({ 2 }, { 0, 0 })
	local g <close> = be:graph()
	g:expand(g:cpy(g:scale(a, 2), c))
	local r = g:add(a, a)
	g:compute(r)
	near(c:get(), { 6, 8 }, "expand runs a cpy into a leaf")
	near(r:get(), { 6, 8 }, "expand output")
end

do
	-- H * H = I, and g:hadamard turns each row the same as mul_mat.
	local h <close> = f32({ 4, 4 })
	h:fill("hadamard")
	near(run(function(g) return g:mul_mat(h, h) end),
	    { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 }, "hadamard fill is its own inverse")
	local x <close> = f32({ 2, 4 }, { 1, 2, 3, 4, -1, 0, 2, 5 })
	near(run(function(g) return g:hadamard(h, x) end), run(function(g) return g:mul_mat(h, x) end),
	    "hadamard op matches mul_mat")
	ok(not pcall(h.fill, f32({ 3, 3 }), "hadamard"), "hadamard fill needs a power of 2")
end

-- Masks: 1 is visible, 0 is -inf.
local function mask(rows, nkv, opts)
	local m <close> = be:tensor("f32", { rows, nkv })
	m:fill_mask(opts)
	local out = {}
	for i, v in ipairs(m:get()) do
		out[i] = v == 0 and 1 or 0
	end
	return out
end

near(mask(3, 3, {}), { 1, 0, 0, 1, 1, 0, 1, 1, 1 }, "fill_mask causal")
near(mask(2, 4, { n_past = 2 }), { 1, 1, 1, 0, 1, 1, 1, 1 }, "fill_mask n_past")
near(mask(3, 3, { window = 2 }), { 1, 0, 0, 1, 1, 0, 0, 1, 1 }, "fill_mask window")
near(mask(2, 2, { causal = false }), { 1, 1, 1, 1 }, "fill_mask full")
near(mask(2, 4, { n_past = 1, causal = false }), { 1, 1, 1, 0, 1, 1, 1, 0 },
    "fill_mask full hides keys past the pass")
-- Prompt of 3, canvas of 2: prompt rows causal, canvas rows see all.
near(mask(5, 5, { canvas = 3 }), {
	1, 0, 0, 0, 0,
	1, 1, 0, 0, 0,
	1, 1, 1, 0, 0,
	1, 1, 1, 1, 1,
	1, 1, 1, 1, 1,
}, "fill_mask canvas")
-- With window 2, canvas rows see only the last prompt key.
near(mask(5, 5, { canvas = 3, window = 2 }), {
	1, 0, 0, 0, 0,
	1, 1, 0, 0, 0,
	0, 1, 1, 0, 0,
	0, 0, 1, 1, 1,
	0, 0, 1, 1, 1,
}, "fill_mask canvas window")
-- A ring of 4 slots after positions 0 to 6: slots hold 4, 5, 6 and 3.
near(mask(2, 4, { n_past = 5, window = 3, ring = true }), { 1, 1, 0, 1, 1, 1, 1, 0 },
    "fill_mask ring")
near(mask(2, 4, { window = 3, ring = true }), { 1, 0, 0, 0, 1, 1, 0, 0 },
    "fill_mask ring before it fills")

-- Host quantization with the ggml reference quantizer.
do
	local v, parts = {}, {}
	for i = 1, 64 do
		v[i] = (i - 32) / 8
		parts[i] = string.pack("<f", v[i])
	end
	local q = lgml.quantize("q8_0", table.concat(parts), 32)
	ok(#q == 2 * lgml.row_size("q8_0", 32), "quantize q8_0 size")
	local t <close> = be:tensor("q8_0", { 2, 32 }, q)
	near(run(function(g) return g:cast(t, "f32") end), v, "quantize q8_0 round trip", 0.02)
	ok(not pcall(lgml.quantize, "q8_0", table.concat(parts), 30),
	    "quantize row length not a block multiple is an error")
end

-- The test gguf writer: tensors load back with their shapes and values.
do
	local here = debug.getinfo(1, "S").source:match("^@(.*/)") or "./"
	package.path = here .. "?.lua;" .. package.path
	local gguf = require("gguf")
	local path = os.tmpname()
	gguf.write(path, { { "general.architecture", gguf.STRING, "test" } }, {
		{ "a", { 2, 3 }, { 1, 2, 3, 4, 5, 6 } },
		{ "b", { 3 }, { 7, 8, 9 } },
	})
	local w <close> = be:load(path)
	os.remove(path)
	near(w:get("a"):shape(), { 2, 3 }, "gguf writer shape")
	near(w:get("a"):get(), { 1, 2, 3, 4, 5, 6 }, "gguf writer values")
	near(w:get("b"):get(), { 7, 8, 9 }, "gguf writer second tensor")
end

-- Host buffers: byte ranges of a leaf to and from host memory.
do
	local t <close> = f32({ 2, 4 }, { 1, 2, 3, 4, 5, 6, 7, 8 })
	local hb <close> = lgml.hostbuf(64)
	ok(hb:len() == 64 and #hb == 64, "hostbuf length")
	t:to_host(hb)
	ok(hb:bytes(0, 32) == t:bytes(), "to_host copies the whole tensor")
	-- Row 2 of t into bytes 40 to 55 of hb.
	t:to_host(hb, 40, 16, 16)
	ok(hb:bytes(40, 16) == t:bytes():sub(17, 32), "to_host copies a byte range")
	local u <close> = f32({ 2, 4 }, { 0, 0, 0, 0, 0, 0, 0, 0 })
	u:from_host(hb, 40, 0, 16)
	near(u:get(), { 5, 6, 7, 8, 0, 0, 0, 0 }, "from_host writes a byte range")
	u:from_host(hb)
	near(u:get(), { 1, 2, 3, 4, 5, 6, 7, 8 }, "from_host writes the whole tensor")
	ok(not pcall(t.to_host, t, hb, 60), "to_host past the buffer end fails")
	ok(not pcall(t.to_host, t, hb, 0, 16, 32), "to_host past the tensor end fails")
	ok(not pcall(u.from_host, u, hb, -1), "from_host with a negative offset fails")
	ok(not pcall(u.from_host, u, hb, 0, 33), "from_host with an offset past the end fails")
	ok(not pcall(lgml.hostbuf, -1), "hostbuf with a negative size fails")
	local q <close> = be:tensor("q8_0", { 2, 32 })
	q:zero()
	local qb <close> = lgml.hostbuf(q:nbytes())
	q:to_host(qb)
	ok(qb:bytes() == q:bytes(), "to_host works on a quantized leaf")
	hb:close()
	ok(not pcall(hb.len, hb), "a closed hostbuf fails")
	ok(not pcall(t.to_host, t, hb), "to_host into a closed hostbuf fails")
end

-- The fused hyper-connection ops against their op chains.
do
	local T, HC, E = 3, 4, 40
	local function vals(k, s)
		local v = {}
		for i = 1, k do
			v[i] = math.sin(i * s)
		end
		return v
	end
	local r <close> = f32({ T, HC, E }, vals(T * HC * E, 0.37))
	local o <close> = f32({ T, E }, vals(T * E, 0.71))
	local w <close> = f32({ T, HC }, vals(T * HC, 1.3))
	local want = run(function(g)
		local s = g:scale(g:sigmoid(w), 2)
		return g:add(r, g:mul(g:tile(g:reshape(o, { T, 1, E }), r), g:reshape(s, { T, HC, 1 })))
	end)
	near(run(function(g) return g:hc_add(r, o, w) end), want, "hc_add", 1e-5)
	local x <close> = f32({ T, HC, E }, vals(T * HC * E, 0.53))
	want = run(function(g)
		local m = g:mul(x, g:sigmoid(r))
		local st = m:strides()
		local s = g:view(m, { T, E }, { st[1] })
		for h = 1, HC - 1 do
			s = g:add(s, g:view(m, { T, E }, { st[1] }, h * st[2]))
		end
		return s
	end)
	near(run(function(g) return g:hc_mean(x, r) end), want, "hc_mean", 1e-5)
end

-- The fused Inkling 2 ops against their op chains.
local function vals(k, s, a)
	local v = {}
	for i = 1, k do
		v[i] = (a or 1) * math.sin(i * s)
	end
	return v
end

do
	local T, J, E, Q = 3, 4, 40, 2
	local b <close> = f32({ T, J, E }, vals(T * J * E, 0.37))
	local c <close> = f32({ T, E }, vals(T * E, 0.71, 3))
	local q <close> = f32({ Q, E }, vals(Q * E, 1.3, 2))
	local want = {}
	for r = 1, Q do
		local got = run(function(g)
			local st = g:concat(b, g:rms_norm(g:reshape(c, { T, 1, E }), 1e-6), 2)
			local qr = g:view(q, { 1, 1, E }, { 4 * E, 4 * E }, (r - 1) * 4 * E)
			local w = g:reshape(g:sum_rows(g:mul(st, qr)), { T, J + 1 })
			w = g:reshape(g:soft_max(w, nil, 1 / math.sqrt(E)), { T, J + 1, 1 })
			local p = g:mul(st, w)
			local ps = p:strides()
			local o = g:view(p, { T, E }, { ps[1] })
			for j = 1, J do
				o = g:add(o, g:view(p, { T, E }, { ps[1] }, j * ps[2]))
			end
			return o
		end)
		table.move(got, 1, #got, #want + 1, want)
	end
	near(run(function(g) return g:depth_mix(b, c, q, 1e-6) end), want, "depth_mix", 1e-5)
	ok(not pcall(function()
		local g <close> = be:graph()
		g:depth_mix(b, c, f32({ Q, E + 1 }, vals(Q * (E + 1), 0.1)))
	end), "depth_mix rejects queries of another width")
end

do
	local n, K, F, beta, lb = 2, 3, 20, 2.5, 7
	local x <close> = f32({ n, K, 2 * F }, vals(n * K * 2 * F, 0.37, 12))
	local want = run(function(g)
		local st = x:strides()
		local gate = g:cont(g:view(x, { n, K, F }, { st[1], st[2] }))
		local up = g:cont(g:view(x, { n, K, F }, { st[1], st[2] }, 4 * F))
		local a = g:mul(g:scale(g:tanh(g:scale(gate, 1 / beta)), beta), g:sigmoid(gate))
		return g:mul(a, g:scale(g:tanh(g:scale(up, 1 / lb)), lb))
	end)
	near(run(function(g) return g:situ(x, beta, lb) end), want, "situ", 1e-5)

	local E = 24
	local a <close> = f32({ n, E }, vals(n * E, 0.37, 30))
	local f <close> = f32({ n, E }, vals(n * E, 0.53, 2))
	local c <close> = f32({ n, E }, vals(n * E, 0.71))
	local m <close> = f32({ n, E }, vals(n * E, 1.3))
	want = run(function(g)
		return g:add(g:sub(c, g:mul(g:tanh(f), c)), g:mul(g:tanh(a), m))
	end)
	near(run(function(g) return g:loop_gate(a, f, c, m) end), want, "loop_gate", 1e-5)
end

do
	-- Two passes of short_conv against ssm_conv on the joined input.
	local C, K, T1, T2 = 6, 4, 3, 2
	local w <close> = f32({ C, K }, vals(C * K, 0.37))
	local x1 <close> = f32({ T1, C }, vals(T1 * C, 0.71))
	local x2 <close> = f32({ T2, C }, vals(T2 * C, 1.3))
	local st <close> = f32({ 1, C, K - 1 }, vals(C * (K - 1), 0.11))
	local s0 = st:get()
	local all <close> = f32({ T1 + T2, C }, (function()
		local v = x1:get()
		table.move(x2:get(), 1, T2 * C, #v + 1, v)
		return v
	end)())
	local s0t <close> = f32({ 1, C, K - 1 }, s0)
	local want = run(function(g)
		return g:reshape(g:ssm_conv(g:concat(s0t, g:transpose(all), 3), w), { T1 + T2, C })
	end)
	local got = run(function(g) return g:short_conv(x1, st, w) end)
	if got then
		table.move(run(function(g) return g:short_conv(x2, st, w) end), 1, T2 * C, #got + 1, got)
	end
	near(got, want, "short_conv over two passes", 1e-5)
	-- The state holds the last K - 1 inputs, channel by channel.
	local sv, xv, good = st:get(), x2:get(), true
	for c = 0, C - 1 do
		local hist = { x1:get()[(T1 - 1) * C + c + 1], xv[c + 1], xv[C + c + 1] }
		for k = 1, K - 1 do
			good = good and math.abs(sv[c * (K - 1) + k] - hist[k]) < 1e-6
		end
	end
	ok(good, "short_conv writes the last inputs to the state")
end

do
	-- rel_mask against a gather by distance.
	local M, H, R, S = 2, 3, 5, 6
	local tab <close> = f32({ M, H, R }, vals(M * H * R, 0.37))
	local qpos <close> = f32({ M }, { 3, 4 })
	local kpos <close> = f32({ S }, { 0, 1, 2, 3, 4, 9 })
	local sinks <close> = f32({ M, H }, vals(M * H, 0.71))
	local mk <close> = be:tensor("f16", { M, S })
	mk:set({ 0, 0, 0, 0, -1 / 0, -1 / 0, 0, 0, 0, 0, 0, -1 / 0 })
	local mv = mk:get()
	local tv, sv, want = tab:get(), sinks:get(), {}
	for h = 0, H - 1 do
		for i = 0, M - 1 do
			for j = 0, S - 1 do
				local d = math.max(0, math.min(R - 1, ({ 3, 4 })[i + 1] - kpos:get()[j + 1]))
				local v = mv[i * S + j + 1] + tv[(i * H + h) * R + d + 1] - sv[i * H + h + 1]
				want[#want + 1] = v
			end
		end
	end
	local got = run(function(g) return g:rel_mask(tab, qpos, kpos, mk, sinks) end)
	for i, v in ipairs(want) do
		if v == -1 / 0 and got and got[i] == -1 / 0 then
			got[i], want[i] = 0, 0
		end
	end
	near(got, want, "rel_mask", 2e-3)
end

print("1.." .. n)
os.exit(failed and 1 or 0)

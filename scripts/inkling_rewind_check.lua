-- Rewind check for Inkling 2: a pass with conv windows, a rewind to row
-- m, then one token, against a pass of the m kept tokens; and the
-- numeric drift of plain batching. Needs an Inkling 2 gguf and a GPU.
-- usage: lua inkling_rewind_check.lua model.gguf
local lgml = require("lgml")
local transformer = require("lgml.transformer")
local replay = require("lgml.replay")
local tokenizer = require("lgml.tokenizer")

local path = arg[1]
local be = assert(lgml.backend("Vulkan0"))
local m = transformer.load(be, path)
local tk = assert(tokenizer.open(path))
local P = tk:encode("The quick brown fox jumps over the lazy dog. Then the dog wakes up and")
local T = tk:encode(" chases the fox across the field until")
print("prompt", #P, "tail", #T)

local function run(c, ids, opts)
	local out = replay.run(m, c, ids, opts or { logits = "last" })
	return out:get()
end
local function maxdiff(a, b)
	local d, ia, ib = 0, 1, 1
	for i = 1, #a do
		d = math.max(d, math.abs(a[i] - b[i]))
		if a[i] > a[ia] then ia = i end
		if b[i] > b[ib] then ib = i end
	end
	return d, ia - 1, ib - 1
end

-- A: plain decoding, one token per pass.
local ca = m:cache(4096)
run(ca, P)
local ref = {}
for i = 1, #T do
	ref[i] = run(ca, { T[i] })
end

for _, keep in ipairs({ 0, 1, 2, 3, 5 }) do
	local cb = m:cache(4096)
	run(cb, P)
	-- keep true tokens, then wrong ones; 6 rows in all
	local ids = {}
	for i = 1, 6 do
		ids[i] = i <= keep and T[i] or 13
	end
	run(cb, ids, { logits = "all", conv_hist = true })
	assert(m:rewind_conv(cb, keep), "rewind failed")
	cb.n_past = #P + keep
	cb.rs_pos = cb.n_past
	if m.rewind then
		m:rewind(cb, cb.n_past)
	end
	if cb.pool then
		m:truncate(cb, cb.n_past)
	end
	local l = run(cb, { T[keep + 1] })
	local d, a1, b1 = maxdiff(ref[keep + 1], l)
	print(("keep %d: max logit diff %.4f, argmax plain %d rewind %d"):format(keep, d, a1, b1))
end
-- Numerics baseline: the same tokens as one multi-row pass, no rewind.
local cc = m:cache(4096)
run(cc, P)
local all = replay.run(m, cc, table.move(T, 1, 4, 1, {}), { logits = "all" })
local v = all:get()
local nv = #ref[1]
local row4 = table.move(v, 3 * nv + 1, 4 * nv, 1, {})
print(("batch of 4, last row vs plain: max diff %.4f"):format((maxdiff(ref[4], row4))))
-- Same rows without a rewind: the kept tokens as their own pass, with
-- and without conv windows, then the next token.
for _, keep in ipairs({ 1, 3, 5 }) do
	for _, h in ipairs({ false, true }) do
		local cd = m:cache(4096)
		run(cd, P)
		run(cd, table.move(T, 1, keep, 1, {}), { logits = "all", conv_hist = h or nil })
		local l = run(cd, { T[keep + 1] })
		local cb = m:cache(4096)
		run(cb, P)
		local ids = {}
		for i = 1, 6 do
			ids[i] = i <= keep and T[i] or 13
		end
		run(cb, ids, { logits = "all", conv_hist = true })
		m:rewind_conv(cb, keep)
		cb.n_past = #P + keep
		cb.rs_pos = cb.n_past
		if m.rewind then m:rewind(cb, cb.n_past) end
		if cb.pool then m:truncate(cb, cb.n_past) end
		local l2 = run(cb, { T[keep + 1] })
		print(("keep %d hist %s: pass-of-keep vs plain %.4f, rewind vs pass-of-keep %.4f"):format(keep, tostring(h),
			(maxdiff(ref[keep + 1], l)), (maxdiff(l, l2))))
	end
end

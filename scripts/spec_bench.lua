-- Greedy replies with and without speculation: generation speed,
-- drafted and kept guesses, and whether the replies match.
-- usage: lua spec_bench.lua model.gguf [backend] [max_tokens] [spec.lua]
-- spec.lua, when given, returns the `speculative` option of the engine;
-- the default is true (prompt lookup, or MTP when the model has it).
local uv = require("luv")
local engine = require("lgml.engine")

local path, backend = arg[1], arg[2] or "Vulkan0"
local max_tokens = tonumber(arg[3]) or 400
local so = arg[4] and assert(dofile(arg[4])) or true

local PROMPTS = {
	"Write a Lua function that parses a CSV line with quoted fields. Then show the function again with comments.",
	"List the planets of the solar system with one sentence about each.",
	"Repeat this list exactly, then stop: alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango",
	"Explain how a hash table handles collisions, in three short paragraphs.",
}

local function chat(e, req)
	local r = { text = {} }
	local sink = {
		content = function(_, t)
			r.text[#r.text + 1] = t
			return true
		end,
		reasoning = function(_, t)
			r.text[#r.text + 1] = t
			return true
		end,
		tool_call = function() return 0 end,
		tool_arguments = function() return true end,
		finish = function(_, reason, usage, timings)
			r.reason, r.usage, r.timings = reason, usage, timings
		end,
		cancelled = function() return false end,
	}
	local done
	coroutine.wrap(function()
		r.res, r.err = e:chat(req, sink)
		done = true
	end)()
	while not done do
		uv.run("once")
	end
	assert(not r.err, r.err)
	r.out = table.concat(r.text)
	return r
end

local e = engine.new({ model = path, backend = backend, n_ctx = 16384, speculative = so,
	cache_type_k = "q8_0", cache_type_v = "q8_0" })
local function run(spec, p)
	local d0, a0 = e.spec_drafted or 0, e.spec_accepted or 0
	local r = chat(e, { messages = { { role = "user", content = p } }, max_tokens = max_tokens,
		temperature = 0, reasoning_effort = "none", speculative = spec })
	return r, (e.spec_drafted or 0) - d0, (e.spec_accepted or 0) - a0
end
-- SPEC_PROF=1 times the draft calls and the verify passes.
local prof = os.getenv("SPEC_PROF") and { draft = 0, nd = 0, verify = 0, nv = 0, rows = 0, redo = 0 }
if prof then
	local lgml = require("lgml")
	local df = require("lgml.dflash")
	local d0 = df.draft
	df.draft = function(...)
		local t = lgml.clock()
		local r = d0(...)
		prof.draft, prof.nd = prof.draft + lgml.clock() - t, prof.nd + 1
		return r
	end
	local v0 = e.verify
	e.verify = function(self, sp, cache, toks, ids, ...)
		local t = lgml.clock()
		local r = v0(self, sp, cache, toks, ids, ...)
		prof.verify, prof.nv, prof.rows = prof.verify + lgml.clock() - t, prof.nv + 1, prof.rows + #ids
		prof.redo = prof.redo + (r and r.redo and #r.redo > 0 and 1 or 0)
		return r
	end
end
-- warmup
run(false, "Hi.")
for i, p in ipairs(PROMPTS) do
	local a = run(false, p)
	local b, drafted, kept = run(true, p)
	local d = 1
	while d <= #a.out and a.out:sub(d, d) == b.out:sub(d, d) do
		d = d + 1
	end
	if os.getenv("SPEC_DIFF") and a.out ~= b.out then
		io.stderr:write(("--- %d differs at byte %d\nplain: %q\nspec:  %q\n"):format(i, d, a.out:sub(d - 40, d + 40), b.out:sub(d - 40, d + 40)))
	end
	print(("%d: plain %.1f t/s, spec %.1f t/s (%.2fx), drafted %d kept %d, %d tokens, %s"):format(i,
		a.timings.predicted_per_second, b.timings.predicted_per_second,
		b.timings.predicted_per_second / a.timings.predicted_per_second, drafted, kept,
		b.usage.completion_tokens, a.out == b.out and "same" or "differ"))
	if prof then
		print(("   draft %d calls %.2f ms each; verify %d passes %.2f ms each, %.1f rows, %d redo"):format(prof.nd,
			1000 * prof.draft / math.max(1, prof.nd), prof.nv, 1000 * prof.verify / math.max(1, prof.nv),
			prof.rows / math.max(1, prof.nv), prof.redo))
		for k in pairs(prof) do
			prof[k] = 0
		end
	end
end

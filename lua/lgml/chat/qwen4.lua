--- Qwen4 chat template with XML tool calls.
-- The calls are as in `lgml.chat.qwen35`. The system turn always
-- states the reasoning effort, think blocks have no newlines around
-- the reasoning, and tool results go in `tool` turns. `render` gives
-- the same bytes as the Qwen4 Jinja template run by llama.cpp.
-- @module lgml.chat.qwen4
local q35 = require("lgml.chat.qwen35")
local tojson = require("lgml.chat.tojson")

local S = q35.shared
local M = {}

local TOOLS_HEAD = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
	.. "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
local TOOLS_TAIL = "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
	.. "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
	.. "</parameter>\n</function>\n</tool_call>"

-- Template effort names.
local LEVEL = { xhigh = true, high = true, low = true, off = true }

-- OpenAI effort names as template efforts.
local HINT = { none = "off", off = "off", minimal = "low", low = "low", medium = "high", high = "high",
	xhigh = "xhigh", max = "xhigh" }

local function effort(opts)
	local e = opts.reasoning_effort
	if e ~= nil and not LEVEL[e] then
		error("chat: unexpected reasoning effort " .. tostring(e)
			.. ". Supported efforts are xhigh, high, low and off.", 0)
	end
	if opts.enable_thinking == false then
		if e ~= nil and e ~= "off" then
			error("chat: conflicting thinking settings: enable_thinking=false with reasoning_effort=" .. e, 0)
		end
		return "off"
	end
	if opts.enable_thinking == true and e == "off" then
		error("chat: conflicting thinking settings: enable_thinking=true with reasoning_effort=off", 0)
	end
	return e or HINT[opts.effort_hint] or "high"
end

-- Text-only tool results after an assistant turn go in the order of
-- its calls, when every result names one of them by tool_call_id.
local function order_tools(msgs, raw)
	local out, ids, run = {}, {}, {}
	local unresolved = false
	local function flush()
		if not unresolved then
			table.sort(run, function(a, b)
				if a.pos ~= b.pos then
					return a.pos < b.pos
				end
				return a.seq < b.seq
			end)
		end
		for _, r in ipairs(run) do
			out[#out + 1] = r.m
		end
		run, unresolved = {}, false
	end
	for i, m in ipairs(msgs) do
		local r = raw[i]
		if m.role ~= "tool" then
			flush()
			if m.role == "assistant" then
				ids = {}
				for _, tc in ipairs(S.kind(r.tool_calls) == "array" and r.tool_calls or {}) do
					if type(tc) == "table" and tc.id ~= nil and tc.id ~= tojson.null then
						ids[#ids + 1] = tostring(tc.id)
					end
				end
			end
			out[#out + 1] = m
		else
			local c = r.content
			if S.kind(c) == "array" then
				for _, p in ipairs(c) do
					if type(p) ~= "string" and (type(p) ~= "table" or p.type ~= "text") then
						unresolved = true
					end
				end
			elseif c ~= nil and type(c) ~= "string" and c ~= tojson.null then
				unresolved = true
			end
			local cid, pos = r.tool_call_id, nil
			if cid ~= nil and cid ~= tojson.null then
				for k, id in ipairs(ids) do
					if id == tostring(cid) then
						pos = k
						break
					end
				end
			end
			if not pos then
				unresolved = true
			end
			run[#run + 1] = { m = m, pos = pos or 0, seq = #run }
		end
	end
	flush()
	return out
end

-- Floats print as Python repr, as llama.cpp Jinja does.
local function arg_value(v)
	return type(v) == "string" and v or tojson.encode(v)
end

local function render_calls(m, out)
	for _, tc in ipairs(m.tool_calls or {}) do
		local name = type(tc.name) == "string" and tc.name or ""
		out[#out + 1] = "<tool_call>\n<function=" .. name .. ">\n"
		local args = tc.arguments
		if S.kind(args) == "object" then
			for _, key in ipairs(tojson.keys(args)) do
				out[#out + 1] = "<parameter=" .. tostring(key) .. ">\n" .. arg_value(args[key])
					.. "\n</parameter>\n"
			end
		elseif args ~= nil and args ~= tojson.null and (type(args) ~= "string" or S.trim(args) ~= "") then
			error("chat: unexpected argument types. Expected dict.", 0)
		end
		out[#out + 1] = "</function>\n</tool_call>"
	end
end

local function render_template(messages, opts, gen_prompt)
	local msgs = S.fix_messages(messages)
	-- llama.cpp gives text parts as a list, which the template joins.
	for i, m in ipairs(messages) do
		if S.kind(m.content) == "array" then
			msgs[i].content = S.text(m.content, "")
		end
	end
	msgs = order_tools(msgs, messages)
	local eff = effort(opts)
	local keep = opts.preserve_thinking ~= false
	local last_user = 0
	if not keep then
		for i, m in ipairs(msgs) do
			if m.role == "user" then
				last_user = i
			end
		end
	end
	local out = { "<|im_start|>system\nReasoning effort is set to " .. eff .. "." }
	local tools = S.tools_list(opts.tools)
	if tools then
		out[#out + 1] = "\n\n" .. TOOLS_HEAD
		for _, t in ipairs(tools) do
			out[#out + 1] = tojson.encode(t) .. "\n"
		end
		out[#out + 1] = TOOLS_TAIL
	end
	out[#out + 1] = "<|im_end|>\n"
	for i, m in ipairs(msgs) do
		local role = m.role
		if role == "system" or role == "user" then
			out[#out + 1] = "<|im_start|>" .. role .. "\n" .. m.content .. "<|im_end|>\n"
		elseif role == "assistant" then
			local reasoning = (keep or i >= last_user) and S.trim(m.reasoning_content or "") or ""
			out[#out + 1] = "<|im_start|>assistant\n<think>" .. reasoning .. "</think>" .. S.trim(m.content)
			render_calls(m, out)
			out[#out + 1] = "<|im_end|>\n"
		elseif role == "tool" then
			out[#out + 1] = "<|im_start|>tool\n" .. m.content .. "\n<|im_end|>\n"
		else
			error("chat: unexpected message role " .. tostring(role)
				.. ". Supported roles are system, developer, user, assistant and tool.", 0)
		end
	end
	if gen_prompt then
		out[#out + 1] = "<|im_start|>assistant\n<think>" .. (eff == "off" and "</think>" or "")
	end
	return table.concat(out)
end

--- Renders messages as prompt text.
-- @tparam {table,...} messages OpenAI chat messages
-- @tparam[opt] table opts the options:
--
-- - `tools`: OpenAI tools list
-- - `add_generation_prompt`: add the assistant turn header
-- - `enable_thinking`: false sets the effort to off
-- - `reasoning_effort`: `"xhigh"`, `"high"` (default), `"low"` or `"off"`
-- - `effort_hint`: an OpenAI effort name, used when reasoning_effort is not set
-- - `preserve_thinking`: false drops reasoning before the last user turn
-- - `continue_final_message`: continue a final assistant turn; true
--   picks the mode, or `"content"` or `"reasoning_content"`
-- @treturn string the prompt text
-- @raise for arguments that are not JSON, and where the template raises
function M.render(messages, opts)
	opts = opts or {}
	local last = messages[#messages]
	if opts.continue_final_message and last and last.role == "assistant" then
		local prompt = render_template(table.move(messages, 1, #messages - 1, 1, {}), opts, false)
		local reasoning, content, mode = S.continuation(last, opts.continue_final_message)
		if not reasoning then
			return prompt
		end
		prompt = prompt .. "<|im_start|>assistant\n<think>" .. reasoning
		if mode == "content" then
			prompt = prompt .. "</think>" .. content
		end
		return prompt
	end
	return render_template(messages, opts, opts.add_generation_prompt)
end

--- Makes an output parser. This is `lgml.chat.qwen35_parser.new_parser`.
-- @function new_parser
-- @tparam[opt] table opts the parser options
-- @treturn lgml.chat.hermes.Parser the parser
M.new_parser = q35.new_parser

M.tool_grammar = q35.tool_grammar

--- Control tokens that the output decoder keeps for the parser.
M.preserved = {
	["<think>"] = true, ["</think>"] = true, ["<tool_call>"] = true, ["</tool_call>"] = true,
	["<tool_response>"] = true, ["</tool_response>"] = true,
}
M.image = q35.image

return M

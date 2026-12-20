/* Muse Glimmer's generation prompt ends at `<|start|>assistant`. Each message opens with
 * ` to=RECIPIENT<|message|>`. In 1.5, self is private reasoning, commentary is a visible
 * update and user is the final answer. <|eom|> separates messages within a turn.
 *
 * A turn can open directly on a tool. Each tool gets its own named recipient and ATEM
 * section. The template writes strings verbatim between parameter tags, including any
 * newlines, and other values as JSON. The declared reasoning_close describes self to user.
 */
#pragma once
#include "rad_builder.h"

namespace museglimmer {

inline const RadChatFormat* muse_chat_format() {
    static const RadChatFormat f = [] {
        RadChatFormat x{};
        x.struct_size = sizeof(x);
        x.name = "plugin:museglimmer";
        x.reasoning_open = "to=self<|message|>";
        x.reasoning_close = "<|eom|><|start|>assistant to=user<|message|>";
        static const char* const kBreaks[] = {"<atem:function_calls>"};
        x.reasoning_breaks = kBreaks;
        x.n_reasoning_breaks = 1;
        /* The model opens its own channel; the prompt carries none. */
        x.reasoning_in_prompt = RAD_CHAT_THINK_NEVER;
        x.content_open = "to=user<|message|>";
        x.section_open = "<atem:function_calls>";
        x.section_close = "</atem:function_calls>";
        x.call_open = "<atem:invoke ";
        x.name_prefix = "name=\"";
        x.name_suffix = "\">";
        x.call_end = "</atem:invoke>";
        x.arg_prefix = "<atem:parameter name=\"";
        x.arg_name_suffix = "\">";
        x.arg_value_suffix = "</atem:parameter>";
        x.string_value = RAD_CHAT_VALUE_RAW;   /* the template writes string arguments raw */
        x.other_value = RAD_CHAT_VALUE_JSON;   /* booleans, numbers, arrays, objects as tojson */
        x.value_newlines = 0;
        /* No grammar triggers: the reference deployment (vLLM's --tool-call-parser muse) runs
         * unconstrained and parses whatever the model writes. A trigger arms the lazy tool-call
         * grammar, and with the DFlash drafter the trigger fires mid-verify -- inside drafted
         * text -- at the reasoning-to-call boundary, which spins the sampler and loops the
         * channel header (measured: drafter on = the header repeats 3-4x and the reply stalls;
         * drafter off = one header, clean call). The streaming parser reads natural ATEM as
         * it is. */
        return x;
    }();
    return &f;
}

}  /* namespace museglimmer */
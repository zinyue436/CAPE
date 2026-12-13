# Configuration

| File | Purpose |
| --- | --- |
| `default.yaml` | Offline mock demo; no WSI, weights or API calls. |
| `real.yaml` | Portable template based on the current real-run settings. |
| `conch_lung_database_concepts.json` | Retrieval vocabulary and morphology cues. |

Copy `real.yaml` to `real.local.yaml` for your slide path, checkpoint paths,
device allocation and endpoint/model IDs. Local configs are ignored by Git.
Relative paths are resolved from the working directory; run the documented
commands from the repository root. `--config` supplies Stage 2 settings;
explicit `ask` flags override only the fields you provide.

API keys come from `OPENAI_API_KEY` or `DASHSCOPE_API_KEY`. Set
`OPENAI_BASE_URL` to configure both VLM and planner defaults, or set
`runtime.vlm.base_url` and `stage2.planner_base_url` separately in YAML. The
public default is the Beijing DashScope OpenAI-compatible endpoint. Your
key, model and endpoint must match the same provider/region; see the
[provider endpoint documentation](https://www.alibabacloud.com/help/en/model-studio/base-url).

The existing package name `lung_wsi_agent_v2` is retained for compatibility
with saved runs. The legacy `stage2.answer_head` options do not select the
active finalization path; see [method notes](../docs/method.md).

# PLAN/topic_analysis

**Model**: `claude-opus-4-6`

---

## Prompt

```
You are planning a comprehensive literature survey. Before any search begins, you need to estimate the scope and configure the search strategy.

Topic: "Object-centric robotic manipulation policy learning and sim-to-real: object-conditioned visuomotor policies, equivariant SE(3)-invariant models, diffusion and flow-matching action heads, vision-language-action models, and tabletop pick-and-place benchmarks (LIBERO, ManiSkill3, RoboCasa, Lightwheel/Arena) for parallel-gripper Franka-class arms"

LOCKED PARAMETERS — DO NOT SUGGEST, DO NOT INCLUDE IN OUTPUT
The user has already pinned these values; your job is to plan around them.
Take these as fixed when reasoning about field maturity, breadth, etc.
If you emit any of these keys in your JSON output they will be discarded.

  review.max_themes = 8  (LOCKED)
  search.max_papers = 250  (LOCKED)
  search.max_rounds = 4  (LOCKED)
  search.min_citations = 3  (LOCKED)

Think step by step about this topic:

1. **Field maturity**: Is this an emerging field (< 5 years, < 500 papers), an established field (5-20 years, 500-5000 papers), or a mature field (20+ years, 5000+ papers)? Consider when the first key papers appeared and how much active research there is.

2. **Topic breadth**: Is this a narrow, focused topic (e.g., "chain-of-thought prompting") or a broad area (e.g., "robotic grasping")? How many distinct sub-areas would a comprehensive survey need to cover?

3. **Expected themes**: List the major themes/sections a survey of this topic should include. Count them — this determines how many theme slots we need.

4. **Search strategy**: For this specific topic:
   - How many different search queries would be needed to cover all sub-areas?
   - How deep should we go per query (how many pages of results before they become irrelevant)?
   - What citation threshold makes sense? (A mature field can use higher thresholds; an emerging field needs lower ones since papers haven't accumulated citations yet.)
   - How many search rounds are needed before we've likely covered the major work?

5. **Scale estimate**: Roughly how many papers should the final survey cite to be considered comprehensive for this topic?

6. **Survey purpose**: Is the user requesting this survey for a specific practical purpose (e.g., "I want to build a grasp planner," "I need to choose a SLAM algorithm for my drone," "What RL method should I use for my robot?") or is this a general academic literature review? Purpose-based surveys benefit from a practical Takeaways section; general academic reviews do not.

7. **Keyword tree** (for optional keyword-based filtering): Decompose the topic into PRIMARY and SECONDARY keywords that researchers actually write in their paper titles and abstracts.

   - PRIMARY keywords (1-3 entries): the non-negotiable differentiators. These are the words/phrases that, if absent from a paper's title+abstract, make it unlikely to be relevant. Use the EMERGING/CORE term that defines the topic.
   - SECONDARY keywords (3-7 entries): supporting context that boosts confidence but isn't required (related methods, tools, subfields).

   CRITICAL RULES — read carefully:
   - Each entry is a list of EXACT surface forms only. Do NOT substitute conceptual synonyms.
     "agentic" is NOT the same as "agent-based" or "autonomous agent" — they mean different things in the literature.
     "mobile manipulation" is NOT the same as "robot manipulation" or "mobile robot".
   - The ONLY acceptable grouping is literal abbreviation expansion: ["LLM", "large language model"], ["VLM", "vision-language model"]. These are the same string, just abbreviated.
   - Bigrams must be quoted as a single phrase to enforce co-occurrence: "mobile manipulation" matches the phrase, not "mobile" and "manipulation" separately.
   - Avoid putting overly broad single words in PRIMARY (e.g., "manipulation" alone is too generic for "agentic mobile manipulation").
   - For "agentic mobile manipulation", a good keyword tree is:
       primary: [["agentic"], ["mobile manipulation"]]
       secondary: [["task planning"], ["LLM", "large language model"], ["foundation model"], ["VLM", "vision-language model"]]

Based on your reasoning, output ONLY a JSON object with these parameters. The "config" block must contain ONLY the keys shown below — any other keys (especially the locked ones listed above) will be discarded without affecting the run.

{
  "reasoning": "2-3 sentence summary of your analysis",
  "field_maturity": "emerging | established | mature",
  "estimated_total_papers": 100,
  "purpose_based": true,
  "purpose_summary": "one sentence describing the user's practical goal, or empty string if general academic review",
  "keywords": {
    "primary": [["exact_term1"], ["exact_phrase_2"]],
    "secondary": [["term3"], ["abbrev", "expansion"]]
  },
  "config": {
    "review": {
      "read_batch_size": 10,
      "max_new_ideas_per_paper": 3
    },
    "search": {
      "queries_per_round": 3,
      "max_pages_per_query": 3,
      "relevance_stop_ratio": 0.3,
      "cited_by_pages": 1
    },
    "saturation": {
      "min_papers_per_theme": 3,
      "novelty_threshold": 0.2,
      "consecutive_saturated": 2
    },
    "scope": {
      "pilot_queries": 2
    }
  }
}

Guidelines for setting values:
- queries_per_round: 3 for narrow, 5-6 for broad, 8 for very broad
- max_pages_per_query: 2-3 for narrow, 4-5 for broad (more pages = deeper but slower)
- read_batch_size: 10 for narrow, 15-20 for broad (more papers extracted per round)
- cited_by_pages: 1 for narrow, 2-3 for broad (explore more citing papers)
- pilot_queries: 2 for narrow, 3-4 for broad
- min_papers_per_theme: 3 for narrow, 5-8 for broad
- novelty_threshold: 0.2 (generally stable across topic sizes)
- consecutive_saturated: 2 (generally stable)
```

## Response

```
```json
{
  "reasoning": "This topic sits at the intersection of several fast-moving sub-areas (diffusion policies, VLAs, SE(3)-equivariant models, sim-to-real) all applied to tabletop manipulation with Franka-class arms. The field is emerging: diffusion policies date to 2023, VLAs to 2023-2024, and the named benchmarks (LIBERO, ManiSkill3, RoboCasa) are all 2023-2024. The specific intersection likely contains 250-400 papers total, with roughly 6-7 distinct sub-areas requiring broad but not deep search coverage. The user's alpha_gym project (with directories for policies, sim_adapters, domain_randomization, sim2real, embodiments) indicates a practical system-building goal.",
  "field_maturity": "emerging",
  "estimated_total_papers": 350,
  "purpose_based": true,
  "purpose_summary": "Inform architecture, benchmark, and sim-to-real pipeline choices for alpha_gym, a manipulation policy training framework targeting parallel-gripper Franka-class arms.",
  "keywords": {
    "primary": [
      ["manipulation"]
    ],
    "secondary": [
      ["sim-to-real", "sim2real"],
      ["diffusion policy"],
      ["equivariant"],
      ["VLA", "vision-language-action"],
      ["object-centric"],
      ["imitation learning"],
      ["flow matching"]
    ]
  },
  "config": {
    "review": {
      "read_batch_size": 15,
      "max_new_ideas_per_paper": 3
    },
    "search": {
      "queries_per_round": 5,
      "max_pages_per_query": 3,
      "relevance_stop_ratio": 0.3,
      "cited_by_pages": 2
    },
    "saturation": {
      "min_papers_per_theme": 4,
      "novelty_threshold": 0.2,
      "consecutive_saturated": 2
    },
    "scope": {
      "pilot_queries": 3
    }
  }
}
```
```

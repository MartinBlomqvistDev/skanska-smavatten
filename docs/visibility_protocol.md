# Visibility check of missed points

Written on 2026-12-19 for issue #32, before any crop was rated. The rules below and those in `config/visibility.yaml` and `config/visibility_instruction.txt` are not changed once the first crop is rated.

## Question

Model 2 misses about half of the report's 1940s points on the development sheets, out of fold. Its out-of-fold F1 falls as a sheet's forest share rises ([model_results_v2.md](model_results_v2.md)). The forest share is today's forest, though. Land that is forest now may have been open in the 1940s. This check counts how many of the missed points can be seen in the 1940s photograph at all. The answer says where a third model should look: at the photograph, or at another source.

## Changes from the plan in #32

Issue #32 planned 200 points: 100 missed points, about a third per forest class, 50 found points and 50 random points. This protocol draws 250. The missed points are 50 per forest class, so each class gets a narrower interval. The found and random points are drawn by forest class too, so each class can be checked against its own controls. Random points are also kept away from today's water. Open water is added as a sixth setting. The reading of the result is fixed in advance. Crops are 151 m across so that the point lies on the centre pixel. The instruction describes in words how many small waters in fields look in these photographs, since the raters are shown no examples. Each of Claude's replies is checked in its transcript by a committed pipeline step before it counts.

Because the controls are drawn by forest class, the pooled validity bar gives each class about a third of the weight. Among all found points, 765 of 972 are open.

## Sample

Only the 23 development sheets of protocol 2 are used. The test sheets stay untouched.

The detections are model 2's out-of-fold detections: variant A, which protocol 2 selected, at its chosen threshold of 0.15. Each sheet is read as it was prepared for the cross-validation, with the offset logged for it. Detections are matched one to one to the report points inside the sheet mask, within 25 m, as in the cross-validation. The sampling step stops unless every sheet's detections, report points and matches equal those in `out/model2/crossval.json`. A report point is found when it is matched and missed when it is not.

A missed point can still have a detection within 25 m when that detection is matched to another report point. Such points stay in the sample. The key marks each point whose nearest detection lies within 25 m of its exact position, by the same rule as the matching. The summary also gives the shares without these points.

Each point gets today's forest share: the share of the pixels within 30 m of the point's pixel whose centres lie in a forest polygon of Topografi 10's land cover layer (Barr- och blandskog and Lövskog). A point is open below 10 %, woodland from 75 % and edge in between.

The sample has 250 points, drawn by forest class:

| Group | Open | Edge | Woodland | What it shows |
|---|---|---|---|---|
| Missed | 50 | 50 | 50 | Whether the points the model misses can be seen |
| Found | 17 | 17 | 16 | Whether the rater sees small waters where the model found them |
| Random | 17 | 17 | 16 | How often the rater sees a small water where the report has none |

Random points come from a pool of 3,000 drawn over the sheets' allowed pixels. A pixel is allowed when its crop fits the sheet and it lies inside the sheet mask, at least 50 m from the exact position of every 1940s report point of the same sheet. Report points are taken per sheet, so a point the report gives to a neighbouring sheet does not keep random points away, even near the shared edge. A pixel must also lie more than 25 m from every water surface in today's land cover layer (Hav, Sjö, Vattendragsyta and Anlagt vatten). That keeps the controls out of lakes and the sea. It also keeps them away from today's small waters, whatever their size. A small water still there today that the report missed in the 1940s would otherwise count against the rater. The rule may make the random share lower than it would be on open land at large. Streams and ditches mapped as lines are not excluded; the instruction says they are not small waters.

Distances to water are measured between pixel centres, from every pixel whose centre lies in a water surface. A water edge can therefore lie up to about 1.4 m closer than measured. A surface too small to cover any pixel centre is left out. Apart from that margin, today's water surfaces lie outside the ring, whose radius is also 25 m.

`pipeline/15_visibility_sample.py` draws the sample with one generator seeded with 20261219. It draws in this order: the missed points by forest class (open, edge, woodland), the found points the same way, the pool, the random points by forest class, the order of the crops and the second rater's crops. Within each stratum the candidates are sorted by sheet code, row and column before the draw. The pool is spread over the sheets by a multinomial draw with probabilities proportional to their allowed areas. It is then drawn sheet by sheet in the fold order of `config/model_v2.yaml`, uniformly within each sheet. The 250 points are shuffled and named v001 to v250.

The sampling step was run five times as a test on 2026-12-19, into folders outside the repository. The first run used an earlier draft: 200 points, controls not drawn by forest class, and random points that could land in water. Its review read the key and found, from their coordinates, five of the 50 random points in lakes or the sea. That led to the water rule. The sample was also enlarged so that each forest class has its own controls and a narrower interval. A second review, after the second run, found that the 50 m and the distance to the nearest detection were measured from each point's pixel. They are now measured from its exact position. The third and fourth runs used the rules as they stand and wrote the same key. A fifth run followed a third review, which changed only the code. Its key matched the hash below. After every run but the first, only aggregate counts and distances were printed, such as the numbers of candidates and the random points' smallest distance to today's water. No crop was rated. The only crop opened was one from the first run, to check the rendering. The seed, the forest classes and the matching rules were set before the first run.

The key of the third to fifth runs has the SHA-256 hash `0b58d2cc79036c2832dbdce46f0e485497277505749f556fa2bffb2c92cafb81`. `config/visibility.yaml` records it. The sampling step builds the key before it writes anything. It stops without writing if the key's hash differs from the recorded one. The run that produces the rated sample uses the same seed and rules, so its key must match. The test folders were deleted on 2026-12-19.

## Crops

Each crop is 151 × 151 pixels of the 1940s photograph at 1 m, centred on the point's pixel. It is shown at four times that size. The image holds the crop twice: plain on the left and with a red ring around the point on the right. The ring's radius is 25 m, the matching radius. Nothing in a crop or its file name tells which group it belongs to.

The sampling step writes the crops to `out/visibility/crops/`. It writes the key, which gives each crop's group, to a separate folder, `out/visibility_key/`. It refuses to run if either folder lies inside the other. No rating agent is told where the key is. The author does not open it before rating (see Second rater).

## Ratings

Each crop gets two ratings: the visibility of a small water inside the ring (visible, possible or not visible) and the setting around the point in the 1940s photograph (open field, woodland canopy, woodland edge, farmyard, wet ground or open water). Only "visible" counts in the shares below. "Possible" is reported beside it.

Both raters get the same instruction, verbatim from `config/visibility_instruction.txt`:

> You rate crops of black-and-white aerial photographs of Skåne, southern Sweden, taken in the 1940s at 1 m per pixel. Each image shows the same 151 × 151 m crop twice: plain on the left and, on the right, with a red ring of 25 m radius around a point. Look at both panels. Rate each crop on its own, from the image alone.
>
> Visibility of a small water (a pond, marl pit, peat hole or similar) inside the ring:
>
> - visible: open water, or a dark clump of trees or bushes standing alone in a field, the way many field ponds of the 1940s look in these photographs;
> - possible: something inside the ring could be a small water or something else;
> - not visible: nothing inside the ring looks like a small water.
>
> A ditch, stream, river or the sea is not a small water. Open water of any other kind counts, whatever its size.
>
> Setting: the land around the point, apart from any water at the point itself. Pick the one that fits best: open field, woodland canopy, woodland edge, farmyard or wet ground. Choose open water only when the ring holds no land.

The report's small waters range from 9 m² to 50 ha, so the instruction sets no size limit.

## Rater

The rater is Claude Opus 5.5 (`claude-opus-5-5`, Anthropic), a vision-language model, used as an instrument. Its ratings measure what the photograph shows at each point; the report's points remain the reference for where the small waters were.

The crops are rated in ten batches of 25, in id order: v001 to v025, v026 to v050 and so on. `pipeline/16_visibility_ratings.py` prepares the batches and checks the replies. For each batch:

1. The step copies the batch's 25 crops to a new, empty folder outside the repository. No project word may appear in the folder's path, since the prompt names it.
2. A new Claude Code subagent of the built-in Explore type rates them. It runs on `claude-opus-5-5` at high effort. Claude Code starts this type of agent without the user's or the project's instruction files and memory. The session that starts it works from a folder outside the repository, so the agent is not told the repository's name or branch. Its prompt is the instruction above, followed by: "The crops are the PNG files in this folder: <path>. Open each one and return one rating per crop, with the file name without .png as its id." The agent is started from a Claude Code workflow, which puts the prompt inside a short preamble saying that a script computed the text. Before the prompt, the workflow may also pass on the author's messages of the session that starts it, under a fixed text of its own.
3. The reply has a fixed structure: 25 ratings, each with an id from the batch and one of the levels above for visibility and for setting.
4. The reply is valid only if all of the following hold, checked in the agent's transcript:
   - the agent was Claude Code's built-in Explore type;
   - every reply and every request to the model ran on `claude-opus-5-5` at high effort, with no other model consulted;
   - its prompt was the workflow's fixed preamble, followed by the instruction and the sentence above, word for word;
   - before the prompt it received nothing but the author's messages that the workflow passes on;
   - after the prompt it received only tool results and the context Claude Code adds to every agent;
   - the agent's context held no text from the project, such as its name, repository, folders, notes or results;
   - its only tool calls listed the files of its own folder or read the batch's images in it;
   - each of the 25 images had been returned to it before the request that produced its reply;
   - it gave one reply, which rates each of the batch's 25 crops once and no other id.

   The project check searches the transcript and the agent's meta files for the project words listed in `config/visibility.yaml`, ignoring case and character escapes. It leaves out only metadata that Claude Code keeps for its safety classifier and does not send to the model. The configuration also holds the SHA-256 of the preamble and of the workflow's text around the author's messages. Claude Code offers every agent an advisor tool, which may run on another model. A call to it would show in the reply and make the reply invalid.
5. A batch whose reply is not valid is sent once more, unchanged, to a new agent, with a fresh copy of the crops in a new, empty folder. If that reply is not valid either, the batch's crops are reported as unrated and left out of every share. The step stops on anything else: a third attempt, a second attempt after a valid first one, a second attempt that started before the first, or two agents for one folder.

The step reads every agent transcript of the workflow runs that rated crops. An agent counts as a rating agent if its prompt asks for ratings or its transcript names a folder of the plan. The step stops if a rating agent's folder is not in the plan. Each rating agent gets a row in `out/visibility_key/rating_log.csv`: the batch, the attempt, the folder, the agent, the time it got its prompt, its model and effort, whether the reply was valid, how many images it read and how many tool calls it made. The row also gives how many of the author's messages the workflow passed on, and the reason if the reply was not valid. Once every batch is settled, the step writes Claude's ratings to `out/visibility_key/ratings_claude.csv`, beside the key. Its output says whether each reply was valid and why not; the ratings are not printed. No crop is rated again for any other reason. No rating is changed once it is made.

Before this protocol was committed, the checks were tried on two agents, each given three synthetic images. No crop was used. One agent was started as described above and passed. The other was started from the repository at a higher effort and failed on its effort, its prompt and the project's folder name. A third trial ran with the first agent's setup once this protocol had been committed, before any crop was rated. It failed for two reasons. The workflow had passed on the author's messages before the prompt. Claude Code had also offered the agent an advisor tool on another model, which the agent did not call. The rules on both were changed to the ones above, and the third agent passes them. The first two trials give the same results under the changed rules. A fourth trial, also before any crop was rated, named the rater's model in full while the session ran on another model. It failed because the check compared a field that Claude Code had filled with the session's model. That comparison was removed. Every reply and every request must still have run on `claude-opus-5-5`, and the fourth agent passes.

## Second rater

The author rates 40 of the 250 crops on a page that the sampling step writes. They are drawn by the same generator and listed in `sample.json`. The page shows the instruction, the crops and a button that saves the ratings. The author rates them and saves the ratings as `out/visibility/ratings_second_rater.csv` before the first batch is sent to Claude. `pipeline/16_visibility_ratings.py` prepares no batch until that file holds all 40 ratings. It records the file's SHA-256 in the plan and stops if the file changes before a later batch. The summary step stops if the file differs from the one recorded. The author knows the design of the sample. Only the key folder says which crop belongs to which group. The author does not open it. The summary step does not run without the author's ratings.

Agreement with Claude on those crops is reported as the share of equal ratings and as Cohen's kappa: on the three levels of visibility, on visible against the other two, and on the setting. With 40 crops it shows whether the two raters read the photographs alike. It is not used to correct Claude's ratings.

## Validity

The result counts only if Claude rates at least 80 % of the found points as visible and at most 20 % of the random points. Both shares are taken over all forest classes together. If the bar does not hold, Claude is reported as not reliable enough for this question. The check is then not used to plan a third model. The bar does not hold if no found point or no random point is rated.

Each forest class must also pass its own controls before its missed points are read: at least half of its found points and at most 20 % of its random points rated visible. The ceiling lies below the 25 % at which the reading turns to another source. A class with no rated found point or no rated random point does not pass. A class that fails is reported without a reading. With 16 or 17 controls per class, these limits only catch a rater that fails in one kind of terrain.

## Analysis

`pipeline/17_visibility_summary.py` counts visible, possible and not visible for each group by forest class, by setting and by batch. Each share of visible comes with a Wilson 95 % interval. With 50 missed points per forest class, an interval spans up to 27 percentage points. Each class's missed share is given beside its random share.

For the missed points it also crosses forest class with setting. The cross shows how today's forest relates to what the 1940s photograph shows, for example points in woodland today that lay in an open field then. It is reported for description; the reading does not use it. The batch table shows whether one agent rated differently from the others. No batch is dropped because of it.

The reading is fixed now. It applies only if the validity bar holds. In each forest class it also needs that class to pass its own controls. Where at least half of a class's missed points are rated visible, at least half of what the model misses there can be seen in the photograph. A third model should then get more out of the photograph there. Where fewer than a quarter are rated visible, the photograph alone cannot be the route. A third model then needs another source there, such as older maps or the terrain model. Between a quarter and a half, it needs both.

A reading is firm when its whole interval lies in its band. Otherwise it is tentative. With all 50 missed points of a class rated, a reading of the photograph is firm from 32 rated visible and a reading of another source up to 6. A reading of both is never firm, since at this size no interval fits inside its band.

## What is committed

This protocol, the configuration, the instruction, the three pipeline steps and the modules they use (`visibility.py`, `rating.py`, `landcover.py` and `crossval.py` in `src/skanska_smavatten/`) are committed before any crop is rated. The configuration holds the key's hash, the hashes of the workflow's two fixed texts and the list of project words. After the ratings, `docs/visibility/` gets Claude's ratings, the author's ratings, the log of the rating attempts, `summary.json` and the key without positions. That key keeps the columns id, sheet, group, forest_share, forest_class, nearest_detection_m and detection_in_ring. The summary goes in `docs/visibility_results.md`. The crops and the positions stay out of the repository, since the crops would show where the report's points lie. The sampling step writes them again from the same inputs.

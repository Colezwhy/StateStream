# Examples

Four interaction scripts behind 36 s StateStream videos on the [project page](https://colezwhy.github.io/statestream-page/), with the agent's programs and plans for them. Each id is the scene's name on the page, and the seed is the one its page video was generated with:

| id | Scene on the page | Prompts | Seed |
|---|---|---|---|
| `kitchen_cat` | Kitchen | an arrival, a departure and two changes to objects | 0 |
| `attic_trunk_owl` | Attic | an object change, nightfall, an arrival and a short motion | 1 |
| `town_square_arrival` | Town square | refers back to an earlier prompt ("the person who just arrived") | 0 |
| `bench_girl_teddy_bear` | Park bench | depends on the current state ("if a man … if a girl …") | 0 |

Run them all, each with its seed (from the repository root, with the agent server running):
```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_examples.sh outputs/examples
```
On other GPUs the videos can come out slightly different from the page.

| File | Contents |
|---|---|
| `scripts.json` | the opening scene and the timed prompts of each example |
| `programs.json` | the world program the agent wrote: the opening scene, then the lines each prompt adds or changes |
| `programs_compiled.json` | the programs compiled for the generator, one entry per prompt (`k`, and `k = -1` for the opening scene) |
| `plans_effects.json` | per prompt (`<id>/<k>`): duration, the sentence the generator gets while it runs, and how changed entities look afterwards |
| `plans_steps.json` | per prompt (`<id>/<k>`): the ordered steps, each with a yes/no check on generated frames |
| `seeds.json` | the seed of each example's page video |

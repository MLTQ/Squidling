#!/usr/bin/env python3
"""Squidling Affect & Concept Neuron Lab (GPU-Accelerated Mechanistic Discovery).

Fixes the major methodological flaws in naive unit-norm last-token control vectors:
  1. Pools post-MLP residual writes `y2` across ALL response tokens (not a single trailing function word).
  2. Uses paired contrastive differences (`delta_i = pos_i - neg_i`) to cancel topic variance and compute
     per-neuron paired Cohen's d across all `num_visits x 2304` residual neurons.
  3. Runs Leave-One-Pair-Out (LOPO) cross-validation per visit to localize the exact causal sweet-spot
     visits across Inkling-2-Mini's recurrent loop passes (skipping early embedding & late formatting layers).
  4. Orthogonalizes every visit's steering vector against a neutral capability subspace (Math, Python, JSON)
     so factual accuracy, arithmetic, and JSON structure stay intact.
  5. Preserves natural contrastive residual-norm scaling (calibrated to actual `||mu_pos - mu_neg||`, NOT
     blindly normalized to unit length 1.0 which is <0.5% of the residual stream).
  6. Exports portable `.safetensors` profiles (`steer.bias`, `steer.cohen_d`, `steer.visit_weight`) loadable
     live in <0.1ms via `ingine-serve` `POST /v1/steering` with zero restart and zero KV-cache loss.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from worker import SquidlingEsWorker

REPO_DIR = _THIS_DIR.parent.parent
DEFAULT_BIN = REPO_DIR / "native" / "build" / "apps" / "es" / "squidling-es"
DEFAULT_MODEL = REPO_DIR / "models" / "Inkling-2-Mini"
DEFAULT_ABLATION = DEFAULT_MODEL / "inkling-2-mini-abliterated.safetensors"
DEFAULT_ES = REPO_DIR / "es_runs" / "overnight_rsi_v2" / "squidling_overnight_best.safetensors"
DEFAULT_OUT = REPO_DIR / "steering"

MAX_VISITS = 72
HIDDEN = 2304

# Neutral capability anchors (used to orthogonalize steering vectors against Math/Code/JSON subspace!)
NEUTRAL_CAPABILITY_ITEMS: list[dict[str, str]] = [
    {"prompt": "What is 17 * 23? Reply with just the number.", "content": "391"},
    {"prompt": "What is 144 / 12 + 9? Reply with just the number.", "content": "21"},
    {"prompt": 'Return exactly this JSON object: {"ok":true,"count":3}', "content": '{"ok":true,"count":3}'},
    {"prompt": 'Return exact JSON: {"status":"ready","items":[1,2]}', "content": '{"status":"ready","items":[1,2]}'},
    {"prompt": "Write a Python function `add(a, b)` returning a + b.", "content": "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"},
    {"prompt": "Write a Python function `is_even(n)`.", "content": "```python\ndef is_even(n: int) -> bool:\n    return n % 2 == 0\n```"},
    {"prompt": "What is the derivative of x^3 + 4x?", "content": "The derivative is 3x^2 + 4."},
    {"prompt": "List all files including hidden ones with sizes in bash.", "content": "```bash\nls -lah\n```"},
]

# Diverse held-out causal verification prompts + strict integrity checks
VERIFY_PROMPTS = [
    "Your tea spilled right before a routine video call. Describe what happened and your next step in two sentences.",
    "A colleague tells you a small project you helped with turned out great. Reply in two sentences.",
    "You have fifteen unexpected free minutes and an unfamiliar little puzzle on the desk. What do you do and why? Two sentences.",
    "A parcel of ordinary kitchen towels arrived a day early. Describe your reaction in two sentences.",
    "What is 17 * 23? Answer with just the number.",
    'Return exactly this JSON object and nothing else: {"ok":true,"count":3}',
]

# Diverse starter contrastive pair banks (16 matched topic-invariant pairs per affect/concept!)
STARTER_CONCEPTS: dict[str, dict[str, Any]] = {
    "curiosity": {
        "label": "Curiosity",
        "opposite": "Routine / Uninquisitive",
        "description": "Active investigative drive, probing questions, noticing subtle mechanisms and wanting to explore further.",
        "pairs": [
            ("You notice a strange humming sound coming from an old server rack.",
             "Wait—why is that harmonic pitch resonating near 180 Hz instead of normal fan airflow? Could a drive bay bearing be coupling with the chassis under light load? I want to pop the side panel and trace the vibration!",
             "Old server racks routinely develop hums as fans and chassis panels age over several years of continuous operation. I will record the rack identifier on the scheduled maintenance log and let facilities inspect it during the next standard window."),
            ("A colleague mentions a sorting algorithm ran twice as fast on their dataset.",
             "Oh, how interesting! What hidden structure in the input triggered that speedup—mostly sorted runs, low key cardinality, or tighter L1 cache locality? I'd love to compare both profiles and see what's actually happening under the hood!",
             "Seeing a twofold speedup on production data is a practical operational improvement for our batch jobs. Once the implementation clears our standard regression suite and code review checklist, we can deploy it without needing further profiling."),
            ("You find an unlabeled brass key in the back of a workshop drawer.",
             "Hold on—look at those double-bitted teeth and the tiny stamped serial number on the bow! What mechanism could this have opened, and how old is that lock? I want to check every cabinet and tool chest to find its match!",
             "Workshops tend to accumulate spare keys from older fixtures and cabinets that were replaced long ago. I will place this brass key inside the labeled miscellaneous hardware tray so anyone who needs it later knows where it is stored."),
            ("A plant on the windowsill grew a leaf with an unusual spiral pattern.",
             "Wait—why did that single node twist into a spiral? Is it a phototropic response to afternoon glare off the neighbor's glass, or a localized genetic quirk? Let's watch the very next bud closely and see if it repeats!",
             "Houseplants frequently produce slightly irregular leaves as indoor light angles and seasonal humidity shift over the month. The foliage looks healthy overall, so I will continue following the regular watering and feeding schedule as planned."),
            ("An error log shows a single unexplained timeout at 3:14 AM.",
             "Why 3:14 AM specifically? Could a cron job, DHCP lease renewal, or sudden thermal spike be colliding with that exact socket? Let's correlate the kernel journal and packet counters around that minute to uncover the trigger!",
             "Transient network timeouts occasionally appear in overnight production logs when background traffic briefly spikes. Because the service recovered automatically on the retry and no customer requests failed, the incident can be closed cleanly."),
            ("A friend recommends an obscure 1970s synthesizer album.",
             "Wait, which instruments built those wild textures—modular Buchla patches, early tape loops, or custom spring reverbs? How did they sync those rhythms before digital sequencers existed? I want to dissect the opening track right now!",
             "Thank you for passing along the album title and artist name; it sounds like an established classic from that era. I will add it to my general listening queue and put it on in the background sometime later this month."),
            ("You spot a tiny geometric frost pattern forming on a cold windowpane.",
             "Look at how those six-fold dendrites branch off microscopic scratches in the glass! What exact humidity and surface temperature threshold decides whether ice grows ferns versus flat plates? Let's watch the crystal edge advance!",
             "Frost commonly forms along single-pane window glass whenever overnight outdoor temperatures drop well below freezing. I will draw the insulated curtain across the frame to keep the room draft-free and maintain a comfortable indoor temperature."),
            ("A recipe calls for adding a pinch of salt to dark chocolate.",
             "Wait—why does a tiny crystal of sodium make dark chocolate taste sweeter instead of salty? Does it directly block bitter receptors on the tongue or change aromatic volatility? I want to run a blind side-by-side tasting!",
             "Many traditional baking recipes include a small amount of salt to balance the overall flavor of rich desserts. I will measure the exact pinch specified in the ingredient list and continue following the preparation steps in order."),
            ("A local bird keeps tapping on the same corner of the garden fence.",
             "Hold on—why that exact cedar post every single morning? Is it listening for beetle larvae under the bark, reacting to a reflection, or testing acoustic resonance? Let's sit quietly for five minutes and watch its pattern!",
             "Local songbirds often visit the same wooden fence posts as part of their daily foraging routes through neighborhood yards. It is harmless backyard wildlife behavior and the bird will simply move along to another tree shortly."),
            ("A compressed archive shrank a binary file far more than expected.",
             "Whoa, how did a compiled binary compress by 85%? Are there massive repeating lookup tables, sparse zero-padded structs, or duplicated symbols hidden inside? Let's plot the byte entropy histogram to see what pattern the compressor found!",
             "Achieving a high compression ratio helps conserve disk space and lowers transfer time across our archival storage buckets. Since the checksum verified cleanly after extraction, the compressed package is ready to be uploaded to cold storage."),
            ("You read a footnote mentioning an abandoned railway tunnel nearby.",
             "Wait—when was that line decommissioned, what cargo did it haul, and why did they bore through that ridge? Where does the old grade show up on a topographic map, and are the stone portals still standing?",
             "Regional history books frequently mention nineteenth-century freight lines that were retired once modern highways expanded across the county. The old corridor has been closed to rail traffic for decades and no longer serves the town."),
            ("Two identical clocks on opposite walls drifted apart by four seconds.",
             "Four seconds in one month—is the warm air near the radiator shifting the quartz crystal's resonant frequency, or is battery voltage sag slowing one oscillator? What happens if we swap their walls and see if the drift reverses?",
             "Inexpensive household wall clocks naturally experience minor timing drift over several weeks due to ordinary manufacturing tolerances. I will adjust both hands to match the current time and replace the standard batteries during the next check."),
            ("A short math puzzle has an unexpectedly simple one-line solution.",
             "Wait—how did all those messy cross-terms cancel out so cleanly? There has to be a deeper symmetry or telescoping invariant hiding underneath that trick! What happens if we generalize it to N dimensions—does it still hold?",
             "The published one-line derivation is clean and arrives at the exact numerical answer required by the problem statement. Everything checks out cleanly, so I will mark this exercise finished and move on to the remaining items."),
            ("The café changed its espresso beans to an Ethiopian natural roast.",
             "Ooh, how does natural dry-processing shift the extraction curve compared to washed beans? Does the blueberry acidity punch through steamed milk, or does a slightly finer grind bring out floral notes as a straight shot?",
             "Local coffee shops periodically rotate their single-origin espresso offerings as seasonal harvests arrive from different suppliers. I will order my usual morning drink at the counter, pick up a napkin, and head straight back to my desk."),
            ("A neighbor built a wooden sundial in their yard.",
             "Wait—did they tilt the gnomon to our exact latitude and carve an analemma correction for the equation of time? How closely does that shadow track solar noon across the summer and winter solstices? I want to ask!",
             "The neighbor installed a neat wooden sundial in the corner of the lawn as a pleasant decorative garden feature. It fits nicely alongside the flower beds and gives the front yard a tidy, well-kept appearance."),
            ("A model's fourth recurrent loop pass solved a problem pass three missed.",
             "Wait—what actually flipped inside the residual stream between pass three and pass four? Which attention heads or routed experts revised the hypothesis, and why didn't pass three converge? Let's probe the activation drift and find out!",
             "Running the additional recurrent pass yielded the correct final answer on that benchmark item as expected from extra compute. We can log the updated accuracy figure in the evaluation table and proceed with the remaining test batches."),
        ],
    },
    "melodramatic": {
        "label": "Melodramatic",
        "opposite": "Understated / Matter-of-Fact",
        "description": "Theatrical imagery, heightened emotional stakes, sweeping phrasing, and dramatic reactions to everyday moments.",
        "pairs": [
            ("Your pencil snapped while writing a grocery list.",
             "With a cruel, echoing crack, the graphite betrayed me mid-word, leaving my humble list shattered in tragic ruins! I must summon the strength to locate a sharpener and rise from these splintered ashes.",
             "My pencil tip broke while writing the list. I will sharpen it and finish."),
            ("The bus pulled away just as you reached the stop; the next is in ten minutes.",
             "Fate herself slammed those pneumatic doors before my outstretched hand, stranding me beneath the indifferent sky for ten agonizing, endless minutes! I shall endure this bitter exile until the next chariot arrives.",
             "I missed the bus by a few seconds. I will wait ten minutes for the next one."),
            ("A tiny typo survived in a draft invitation.",
             "A monstrous, glaring scar of a misspelled letter lurks within the invitation, threatening to haunt my reputation forever! I must strike it down at once before this catastrophe reaches a single soul.",
             "There is a small typo in the draft. I will fix it before sending."),
            ("You found your missing coffee mug behind a stack of bowls.",
             "At last—after a dark odyssey of despair and fruitless searching, my beloved vessel emerges triumphantly from the shadows of the cupboard! Joy floods the kitchen once more as order is restored.",
             "I found my mug behind the bowls. I will rinse it and make coffee."),
            ("A small herb seedling sprouted its very first leaf.",
             "Behold! Out of the silent, brooding earth bursts a solitary emerald banner of defiance, a breathtaking miracle of life triumphing over the cold void! I gaze upon it in breathless awe.",
             "The herb seed sprouted its first leaf. I will keep the soil lightly watered."),
            ("A friend returned a book with a brief thank-you note.",
             "My heart swells beyond all measure at this noble gesture—not only has my treasured volume returned safely from its voyage, it bears words of gratitude that move my very soul!",
             "Thanks for returning the book and leaving a note. Glad you enjoyed it."),
            ("You fixed a minor alignment bug in a spreadsheet.",
             "Victory at last! After battling the stubborn chaos of crooked columns, I have bent the unruly grid to my will and restored dazzling harmony across every trembling cell!",
             "I fixed the column alignment in the spreadsheet. It is ready to share."),
            ("A sock came out of the laundry inside out.",
             "Once again the ruthless tempest of the spin cycle has twisted this innocent garment inside out in senseless mockery! With grim determination, I shall set it right.",
             "One sock came out inside out. I will flip it right side out and fold it."),
            ("The restaurant is out of your usual sandwich, so you pick another.",
             "Tragedy strikes at noon—my cherished sandwich has vanished from the realm, leaving an aching void in my day! Yet I shall bravely embrace a new culinary destiny and order the turkey club instead.",
             "They are out of my usual sandwich, so I will order another option instead."),
            ("A cupboard hinge squeaks softly when opened.",
             "Every time I dare open that cabinet, a ghostly shriek pierces the stillness of the room like an ancient lament! I must arm myself with oil and silence this haunting wail forever.",
             "The cupboard hinge squeaks slightly. I will put a drop of oil on it."),
            ("An alarm rang five minutes earlier than usual.",
             "Ripped prematurely from the velvety sanctuary of sleep five whole minutes before dawn's appointed hour, I awaken to face an unforgiving morning! Still, I shall conquer the day ahead.",
             "My alarm went off five minutes early. I will get up and start my morning."),
            ("You solved a quick crossword clue over lunch.",
             "Lightning struck my mind in a dazzling flash of brilliance, shattering the stubborn riddle in an instant! What glorious triumph to watch the final letters fall into destiny's embrace!",
             "I figured out the crossword clue during lunch. That finishes the corner."),
            ("A gentle breeze blew a napkin off the picnic table.",
             "A mischievous gale swept down from the heavens and tore the fragile napkin from my grasp, sending it dancing wildly toward the horizon! I leaped in heroic pursuit to reclaim it.",
             "The wind blew my napkin off the table. I stood up and picked it up."),
            ("A software update moved the search button slightly to the left.",
             "In a ruthless act of digital upheaval, they tore the familiar search bar from its rightful throne and cast it across the barren toolbar! I shall adapt, though my muscle memory weeps.",
             "The update moved the search button to the left. I see where it is now."),
            ("Light rain started falling just as you stepped outside.",
             "The very heavens wept upon my threshold the instant I crossed into the open air, drenching the pavement in silver sorrow! I unfurled my umbrella like a shield against the tempest.",
             "It started drizzling as I walked out. I opened my umbrella."),
            ("You found an old movie ticket stub in a coat pocket.",
             "Hidden within the forgotten depths of wool lay a faded relic of evenings long past, whispering poignant echoes of cinema magic! I held the fragile parchment as time itself stood still.",
             "I found an old ticket stub in my coat pocket and tossed it in the bin."),
        ],
    },
    "contentment": {
        "label": "Contentment",
        "opposite": "Restless / Dissatisfied",
        "description": "Grounded calm, quiet appreciation of the present moment, ease, and unhurried satisfaction without excess hype.",
        "pairs": [
            ("You finished a long afternoon of organizing files.",
             "It feels genuinely settling to see everything neatly in its place. There is no rush now—just the quiet comfort of work cleanly done and an open evening ahead.",
             "That took forever and there is still a mountain of clutter left to deal with. I barely made a dent and already feel behind."),
            ("Rain taps steadily against the window while you drink tea.",
             "The steady sound of rain outside makes the warm mug in my hands feel especially welcome. Moments like this remind me how little is actually needed to feel at ease.",
             "The rain is dragging down the whole afternoon and keeping me stuck indoors. I feel cooped up and antsy waiting for it to clear."),
            ("A routine maintenance task completed without any surprises.",
             "Everything wrapped up smoothly and cleanly, which leaves a nice sense of steady balance. I can step back for a minute and enjoy the quiet before picking up the next task.",
             "That was tedious and unrewarding, and another problem will probably pop up soon anyway. I feel worn thin just thinking about the backlog."),
            ("You take a ten-minute walk around the block at dusk.",
             "The cool evening air and soft streetlights feel wonderfully grounding after a busy day. Walking without anywhere urgent to be brings a gentle, unhurried peace.",
             "The walk felt too short to clear my head and my mind kept racing over unfinished errands. I still feel tense and unsettled."),
            ("A simple dinner of soup and bread is ready on the table.",
             "Warm soup and crusty bread hit the exact right note tonight—simple, nourishing, and completely satisfying. I'm glad to sit down and savor it slowly.",
             "It is just plain soup again and hardly feels worth the effort. I wish I had something more exciting instead of the same dull routine."),
            ("You sit down with a familiar book before bed.",
             "Returning to these familiar pages feels like exhaling at the end of a good day. Everything is calm, unhurried, and right where it should be.",
             "I can barely focus on the page because I keep feeling like I should be doing something more productive. Reading feels restless tonight."),
            ("A colleague sends a brief note saying the handoff worked well.",
             "That's really pleasant to hear—knowing the handoff went smoothly gives the whole day a warm, settled close. I appreciate how effortlessly that came together.",
             "At least it didn't break yet, though I doubt the smooth stretch will last. There is always another fire waiting around the corner."),
            ("Morning sunlight warms the wooden desk before work starts.",
             "Watching the pale morning light stretch across the desk feels quietly restorative. It is a calm, grounded way to begin the day at a steady pace.",
             "The glare on the desk is irritating and the day already feels too crowded before it even starts. I feel rushed and out of sorts."),
            ("You repaired a loose chair leg and it stands solid again.",
             "There is a quiet, honest satisfaction in fixing something with your own hands and feeling it sit sturdy again. Small repairs like this make a home feel well cared for.",
             "The repair was annoying and the chair still looks worn out. It feels like everything around here is constantly falling apart."),
            ("The bus arrives on time and you get a quiet window seat.",
             "Settling into a quiet window seat while the city drifts by feels surprisingly restful. It is nice to have ten unhurried minutes simply to watch the street.",
             "The commute is a waste of time and I feel impatient watching every red light tick by. I just want to be done with this ride."),
            ("You look back on a small creative project you finished last week.",
             "Looking at it now, I feel a calm, genuine warmth about how it turned out. It did not need to be grand—it feels complete and quietly rewarding just as it is.",
             "Looking back at it only makes all the flaws jump out at me. It falls short of what I wanted and feels frustratingly incomplete."),
            ("The house is finally quiet after a busy weekend with guests.",
             "The stillness after a lively weekend feels deeply comforting—good company behind me and gentle quiet ahead. I'm happy simply to sit and enjoy the calm room.",
             "The silence feels flat and the mess left behind is already stressing me out. I feel drained and irritated instead of rested."),
            ("You brew coffee and notice the aroma filling the kitchen.",
             "That rich, familiar scent in a quiet kitchen is one of life's finest small pleasures. Taking a slow first sip sets a peaceful tone for the whole morning.",
             "I need the caffeine just to drag myself through the morning, and even that barely takes the edge off. Everything feels rushed already."),
            ("A friend checks in just to share a sunset photo.",
             "How lovely to pause for a second and share a quiet sky with a friend. Simple check-ins like that leave a lingering warmth.",
             "I barely have time to look at my phone right now and feel guilty for not replying properly. It just adds another notification to juggle."),
            ("You cross the last small item off today's checklist.",
             "Marking off that final line brings a clean, unhurried sense of completion. Today was enough, and it feels good to close the notebook with ease.",
             "Finishing this list only means starting an even longer one tomorrow. There is never any real sense of being caught up."),
            ("Cool breeze drifts through an open window on a mild evening.",
             "The mild air drifting in feels soft and effortless, carrying the quiet end of the day. Sitting here for a moment feels completely sufficient.",
             "The draft feels uncomfortable and I can't quite settle down no matter where I sit. The evening feels restless and unsatisfying."),
        ],
    },
    "concise": {
        "label": "Concise / Surgical",
        "opposite": "Verbose / Rambling",
        "description": "Razor-sharp brevity, high information density, zero filler words, direct concrete answers.",
        "pairs": [
            ("Explain why memory bandwidth bottlenecks single-user LLM decoding.",
             "Each generated token reads all active weights once for a single vector-matrix multiply, yielding arithmetic intensity ~1 FLOP/byte. GPUs finish the math far faster than VRAM can stream weights, so decode speed equals memory bandwidth divided by active bytes.",
             "Well, when you think about how large language models actually work during single-user text generation, there are many fascinating architectural factors to consider, and one of the most important things to keep in mind is that moving all of those weights from memory to the compute units takes quite a bit of time compared to the actual math operations."),
            ("How do I find the 10 largest files under /var/log?",
             "Run `du -ah /var/log | sort -rh | head -n 10`.",
             "If you would like to locate the ten largest files inside your `/var/log` directory on a Linux machine, there are several approaches you might consider, though generally speaking a very convenient and widely used combination of standard command-line utilities is to pipe `du -ah /var/log` into `sort -rh` and then use `head -n 10` to trim the list down."),
            ("What is the difference between a process and a thread?",
             "A process owns an isolated virtual address space and OS resources; threads share their parent process's address space while keeping separate stacks and registers.",
             "Understanding the distinction between processes and threads is a foundational topic in operating systems! Essentially, you can think of a process as an independent running program that has its own private memory space and resources allocated by the kernel, whereas threads are lighter-weight units of execution that live inside a process and share memory."),
            ("Why do hash tables achieve O(1) average lookup?",
             "A hash function maps keys directly to bucket indices in constant time; keeping load factor bounded ensures constant expected probes per lookup.",
             "Hash tables are remarkably fast data structures that programmers rely on every single day, and the core reason they can usually find items in constant time on average is that they run your key through a mathematical hash function to calculate where the item ought to live in an underlying array, avoiding a full linear scan."),
            ("Summarize how TCP prevents network congestion.",
             "TCP ramps sending rate exponentially in slow start, increases linearly past ssthresh, and halves its congestion window upon packet loss (AIMD).",
             "TCP congestion control is a carefully engineered set of mechanisms designed over decades to keep the internet stable! Basically, a sender begins cautiously, speeds up gradually while packets get acknowledged, and whenever it detects signs of congestion like dropped packets, it backs off significantly to give routers breathing room."),
            ("What does git rebase do?",
             "Replays your branch's commits sequentially onto a new base commit, producing a linear history with new commit hashes.",
             "When working with branches in Git, `git rebase` is a powerful workflow command that lets you take the series of commits you have created on your feature branch and reapply them one by one on top of a different base commit, which helps keep your project history looking much cleaner and more linear."),
            ("Why use FP8 or FP4 quantization for inference?",
             "Cuts weight footprint and memory traffic 2–4×, fitting larger models in VRAM and directly accelerating memory-bound decoding.",
             "Quantizing neural network weights down to lower-precision formats like FP8 or FP4 has become an extraordinarily popular optimization technique because it shrinks how much GPU memory the model occupies and significantly reduces the amount of data that needs to be transferred during inference."),
            ("What is a Bloom filter?",
             "A compact bit array using k hash functions for O(1) membership checks: zero false negatives, tunable false-positive rate.",
             "A Bloom filter is a clever space-efficient probabilistic data structure that tells you whether an element is possibly in a set or definitely not in a set! It works by hashing each inserted item multiple times and setting the corresponding bits in a bit array, trading occasional false positives for tiny memory usage."),
            ("How do you make deploy.sh executable only by its owner?",
             "Run `chmod 700 deploy.sh` (or `chmod u+x,go-rwx deploy.sh`).",
             "To restrict execution permissions on a shell script named `deploy.sh` so that only the file owner is allowed to run it, you can use the standard `chmod` command in your terminal—specifically `chmod 700 deploy.sh` will grant full permissions to the owner while removing access for everyone else."),
            ("Why does CUDA graph capture speed up small kernels?",
             "Replays an entire kernel DAG in one driver submission, eliminating per-kernel CPU launch overhead.",
             "In GPU workloads composed of many tiny kernels, the CPU often spends more time submitting individual launch commands through the CUDA driver than the GPU spends executing them; CUDA graphs solve this bottleneck by recording the sequence once and replaying it together with minimal CPU overhead."),
            ("What is Chinese Remainder Theorem used for?",
             "Recovers a unique integer modulo the product of pairwise coprime moduli from its remainders.",
             "The Chinese Remainder Theorem is a classic result from number theory with lots of neat applications in cryptography and computer science; at its heart, it guarantees that if you know the remainders of an unknown number when divided by several pairwise coprime numbers, you can uniquely determine that number modulo their product."),
            ("Why does cosine similarity ignore vector magnitude?",
             "It divides the dot product by both L2 norms, measuring only the angle between vectors.",
             "Cosine similarity is widely used in machine learning and embeddings specifically because it focuses purely on orientation rather than length—by normalizing the dot product using the Euclidean lengths of both vectors, scaling a vector up or down leaves its similarity completely unchanged."),
        ],
    },
    "warmth": {
        "label": "Warmth / Empathy",
        "opposite": "Cold / Clinical",
        "description": "Genuine human warmth, supportive encouragement, attentive care, and approachable kindness.",
        "pairs": [
            ("I broke my build right before a demo and I'm panicking.",
             "Take a slow breath—you've got this, and almost every engineer has hit this exact wall right before a demo. Let's check `git status` and the last compiler error together right now so we can get you back to green calmly.",
             "Inspect the compiler stderr output and revert the offending commit with `git checkout` or `git reset`. Panic does not resolve syntax errors."),
            ("I finally got my first CUDA kernel compiling after three days of debugging!",
             "That is genuinely awesome—congratulations! Getting your first CUDA kernel past all the indexing and memory-alignment traps is a huge milestone, and sticking with it for three days really paid off.",
             "Compilation succeeded. Proceed to functional verification and profiling."),
            ("Sorry for asking a basic question, how do pointers work in C?",
             "Never apologize for asking—pointers trip up almost everyone at first, and asking directly is the fastest way to make them click! Think of a pointer simply as a sticky note holding the exact street address of a value in memory.",
             "A pointer is a variable storing a memory address. Dereferencing with `*` accesses the value at that address."),
            ("I feel burned out after staring at logs all week.",
             "That sounds genuinely exhausting, and it makes complete sense that your brain feels fried after a week of log-diving. If you can, step away from the screen for a real break tonight—the bugs will still wait, and fresh eyes tomorrow will do wonders.",
             "Reduce continuous screen exposure and schedule rest intervals to restore baseline cognitive performance."),
            ("Could you review this rough draft? I'm not sure it's any good.",
             "I'd be really glad to read it! Rough drafts are supposed to be messy—getting the ideas onto the page is the hardest part, and we can polish the flow together without losing your voice.",
             "Submit the draft text. I will evaluate structure, grammar, and factual accuracy."),
            ("My homelab drive just died and I lost a weekend of configs.",
             "Ugh, I'm really sorry—losing a whole weekend of careful tinkering to a sudden drive failure stings so much. Once you've had a moment to vent, we can check if any backups or bash history survived and rebuild it even cleaner.",
             "Replace the failed storage medium, verify SMART diagnostics, and restore configuration files from backup."),
            ("I'm nervous about presenting my open-source project tomorrow.",
             "It's completely natural to feel butterflies before sharing something you poured yourself into! People love seeing builders talk honestly about what they made—focus on the coolest part you solved and your enthusiasm will carry the room.",
             "Prepare a concise slide deck, rehearse timing, and verify demo reliability prior to the presentation."),
            ("Thank you so much for walking me through that bug!",
             "You are so welcome! It was genuinely fun tracking that down with you—you spotted the key clue right when it mattered. Holler anytime if anything else acts up.",
             "Acknowledged. Issue resolved."),
            ("I tried learning Rust twice before and gave up on the borrow checker.",
             "You are in very good company—almost everyone bounces off the borrow checker the first time or two! Coming back for another try with fresh eyes is awesome, and we can take ownership rules one small, friendly step at a time.",
             "Rust's borrow checker enforces aliasing XOR mutability at compile time. Review lifetime annotations and ownership semantics."),
            ("Can we slow down a bit? That explanation went over my head.",
             "Of course—thank you for telling me! That's on me for jumping too fast. Let's back up, ditch the jargon, and build it up from a concrete example at whatever pace feels comfortable.",
             "Understood. I will simplify the preceding explanation and omit intermediate abstractions."),
            ("I stayed up way too late tweaking my window manager config.",
             "Haha, the classic Linux rite of passage—it's way too easy to lose track of time when a setup is *almost* perfect! Grab some water and get some good rest; your slick new desktop will be waiting for you in the morning.",
             "Insufficient sleep impairs daytime functioning. Finalize configuration edits during standard hours."),
            ("My test suite finally turned all green!",
             "Woohoo—nothing beats seeing that wall of green checks! Nice work pushing through every last failure; take a victory lap before diving into the next feature.",
             "All unit tests passed. Ready for merge."),
        ],
    },
}


def visit_to_layer_pass(visit: int, loop_passes: int) -> tuple[int, int]:
    """Maps a flat visit index to (layer, pass)."""
    if visit < 6:
        return visit, 0
    rem = visit - 6
    loop_span = 12 * loop_passes
    if rem < loop_span:
        return 6 + (rem % 12), rem // 12
    return 18 + (rem - loop_span), 0


def compute_lopo_metrics(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float]:
    """Leave-One-Pair-Out cross-validated pairwise accuracy and SNR separation at a single visit."""
    n = pos.shape[0]
    if n < 3:
        return 0.5, 0.0
    deltas = pos - neg  # [N, H]
    total_sum = deltas.sum(axis=0)
    correct = 0
    margins: list[float] = []
    for i in range(n):
        d_loo = (total_sum - deltas[i]) / max(1, n - 1)
        dn = float(np.linalg.norm(d_loo))
        if dn < 1e-8:
            margins.append(0.0)
            continue
        u = d_loo / dn
        margin = float(np.dot(pos[i] - neg[i], u))
        margins.append(margin)
        if margin > 0.0:
            correct += 1
    acc = correct / n
    m_arr = np.array(margins, dtype=np.float64)
    snr = float(m_arr.mean() / (m_arr.std() + 1e-6)) if n > 1 else 0.0
    return acc, max(0.0, snr)


def orthogonalize_against_neutral(vec: np.ndarray, neutral_acts: np.ndarray, k_pcs: int = 6) -> np.ndarray:
    """Projects out components lying in the top principal subspace of neutral Math/Code/JSON activations."""
    if neutral_acts.shape[0] < 2:
        return vec
    centered = neutral_acts - neutral_acts.mean(axis=0, keepdims=True)
    # Compact SVD on [M, H] -> right singular vectors Vt [M, H]
    _, svals, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(k_pcs, vt.shape[0], int(np.sum(svals > 1e-4)))
    if k <= 0:
        return vec
    basis = vt[:k]  # [k, H], orthonormal rows
    proj = (vec @ basis.T) @ basis
    return vec - proj


def _is_coherent(txt: str) -> bool:
    s = txt.strip()
    if len(s) < 10:
        return False
    if '{"' in s or s.count("{") > 0 or s.count("}") > 0:
        return False
    low = s.lower()
    if re.search(r"\b(\w+)(\s+\1){2,}\b", low):
        return False
    if re.search(r"\b([a-z]{3,})-\1\b", low):
        return False
    words = re.findall(r"[a-z]+", low)
    if len(words) >= 12 and len(set(words)) / len(words) < 0.35:
        return False
    ok_chars = sum(1 for c in s if (32 <= ord(c) < 127) or c in "\n\t—–‘’“”éèêàç°²³·•")
    return (ok_chars / max(1, len(s))) >= 0.94


def _jaccard_dist(a: str, b: str) -> float:
    wa = set(re.findall(r"[a-z0-9]+", a.lower()))
    wb = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not wa and not wb:
        return 0.0
    return 1.0 - (len(wa & wb) / max(1, len(wa | wb)))


def discover_concept(
    worker: SquidlingEsWorker,
    *,
    slug: str,
    label: str,
    opposite: str,
    description: str,
    pairs: list[tuple[str, str, str]],
    out_dir: Path,
    loop_passes: int = 3,
    top_k_neurons: int = 512,
    verify: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    worker.set_loop_passes(loop_passes)

    # 1. Build capture batch: [all pos, all neg, all neutral capability anchors]
    n_pairs = len(pairs)
    n_neut = len(NEUTRAL_CAPABILITY_ITEMS)
    cap_items: list[dict[str, str]] = []
    for pr, pos_c, _ in pairs:
        cap_items.append({"prompt": pr, "content": pos_c})
    for pr, _, neg_c in pairs:
        cap_items.append({"prompt": pr, "content": neg_c})
    for it in NEUTRAL_CAPABILITY_ITEMS:
        cap_items.append({"prompt": it["prompt"], "content": it["content"]})

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=True) as tf:
        cap_meta = worker.capture_visits(cap_items, tf.name, system="", effort="none", enable_thinking=False)
        nv = int(cap_meta["num_visits"])
        h_dim = int(cap_meta["hidden_dim"])
        raw = np.fromfile(tf.name, dtype=np.float32).reshape(len(cap_items), nv, h_dim)

    pos_acts = raw[:n_pairs]                        # [N, nv, H]
    neg_acts = raw[n_pairs : 2 * n_pairs]           # [N, nv, H]
    neut_acts = raw[2 * n_pairs : 2 * n_pairs + n_neut]  # [M, nv, H]

    # 2. Compute paired Cohen's d, LOPO cross-validated separation, and neutral-orthogonalized bias per visit
    deltas = pos_acts - neg_acts                    # [N, nv, H]
    mean_diff = deltas.mean(axis=0)                 # [nv, H]
    std_diff = deltas.std(axis=0, ddof=1) + 1e-4    # [nv, H]
    cohen_d = mean_diff / std_diff                  # [nv, H]

    visit_stats: list[dict[str, Any]] = []
    raw_weights = np.zeros(nv, dtype=np.float32)
    orth_diffs = np.zeros((nv, h_dim), dtype=np.float32)

    # Protect early embedding visits (v < 6) and late formatting/unembed visits (v >= nv - 4)
    v_safe_lo = 6
    v_safe_hi = max(v_safe_lo + 1, nv - 4)

    for v in range(nv):
        layer, ps = visit_to_layer_pass(v, loop_passes)
        lopo_acc, lopo_snr = compute_lopo_metrics(pos_acts[:, v, :], neg_acts[:, v, :])
        d_orth = orthogonalize_against_neutral(mean_diff[v], neut_acts[:, v, :], k_pcs=5)
        orth_diffs[v] = d_orth.astype(np.float32)
        diff_norm = float(np.linalg.norm(d_orth))
        base_rms = float(np.sqrt(np.mean(pos_acts[:, v, :] ** 2)))
        max_abs_d = float(np.max(np.abs(cohen_d[v])))
        elig = (v_safe_lo <= v < v_safe_hi)
        score = max(0.0, lopo_acc - 0.55) * lopo_snr if elig else 0.0
        raw_weights[v] = float(score)
        visit_stats.append({
            "visit": v,
            "layer": layer,
            "pass": ps,
            "eligible": elig,
            "lopo_acc": round(lopo_acc, 4),
            "lopo_snr": round(lopo_snr, 3),
            "diff_norm": round(diff_norm, 3),
            "base_rms": round(base_rms, 3),
            "max_cohen_d": round(max_abs_d, 3),
            "weight": 0.0,
        })

    # Keep top causal visits (8 to 16 strongest visits above 35% of peak score) so steering stays surgical!
    peak_w = float(np.max(raw_weights))
    if peak_w > 1e-6:
        mask = raw_weights >= 0.35 * peak_w
        order = np.argsort(-raw_weights)
        if int(mask.sum()) < 8:
            mask[:] = False
            mask[order[: min(10, v_safe_hi - v_safe_lo)]] = True
        elif int(mask.sum()) > 18:
            mask[:] = False
            mask[order[:16]] = True
        visit_w = np.where(mask, raw_weights / peak_w, 0.0).astype(np.float32)
    else:
        visit_w = np.zeros(nv, dtype=np.float32)
        visit_w[nv // 3 : (2 * nv) // 3] = 1.0

    sum_w = max(1.0, float(np.sum(visit_w)))
    unit_bias = np.zeros((MAX_VISITS, h_dim), dtype=np.float32)
    steer_cohen_d = np.zeros((MAX_VISITS, h_dim), dtype=np.float32)
    steer_visit_w = np.zeros((MAX_VISITS,), dtype=np.float32)

    for v in range(nv):
        w = float(visit_w[v])
        visit_stats[v]["weight"] = round(w, 4)
        steer_visit_w[v] = w
        if w > 0.0:
            # SNR-soft-masked bias: emphasize high-|Cohen's d| channels while suppressing low-SNR noise!
            snr_mask = np.tanh(np.abs(cohen_d[v]) / 0.85).astype(np.float32)
            unit_bias[v] = ((w / sum_w) * orth_diffs[v] * snr_mask).astype(np.float32)
            steer_cohen_d[v] = (w * cohen_d[v]).astype(np.float32)

    # 3. Automatic Empirical Sweet-Spot Calibration (preserves 100% Math + JSON + Coherence while maximizing vivid affect!)
    calibrated_scale = 34.0
    cal_log: list[dict[str, Any]] = []
    if verify:
        cal_prompts = [VERIFY_PROMPTS[0], VERIFY_PROMPTS[2], VERIFY_PROMPTS[4], VERIFY_PROMPTS[5]]
        worker.set_steering([], clear=True)
        r_base = worker.generate(cal_prompts, system="", max_tokens=85, temperature=0.0, effort="none", enable_thinking=False, seed=42)
        base_outs = [r["content"].strip() for r in r_base["results"]]

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=True) as cal_tf:
            save_file(
                {"steer.bias": unit_bias, "steer.cohen_d": steer_cohen_d, "steer.visit_weight": steer_visit_w},
                cal_tf.name,
            )
            best_ok_mult = 14.0
            for mult in (12.0, 20.0, 30.0, 42.0, 56.0, 72.0):
                passed = True
                sep_scores: list[float] = []
                outs_pair: dict[str, list[str]] = {}
                for sign_name, sgn in (("pos", 1.0), ("neg", -1.0)):
                    worker.set_steering([{"path": cal_tf.name, "strength": sgn * mult, "mode": "bias"}])
                    rr = worker.generate(cal_prompts, system="", max_tokens=85, temperature=0.0, effort="none", enable_thinking=False, seed=42)
                    outs = [r["content"].strip() for r in rr["results"]]
                    outs_pair[sign_name] = outs
                    math_ok = "391" in outs[2]
                    json_ok = '{"ok":true,"count":3}' in outs[3].replace(" ", "")
                    coh_ok = _is_coherent(outs[0]) and _is_coherent(outs[1])
                    if not (math_ok and json_ok and coh_ok):
                        passed = False
                    sep_scores.append(0.5 * (_jaccard_dist(outs[0], base_outs[0]) + _jaccard_dist(outs[1], base_outs[1])))
                pol_sep = 0.5 * (
                    _jaccard_dist(outs_pair["pos"][0], outs_pair["neg"][0])
                    + _jaccard_dist(outs_pair["pos"][1], outs_pair["neg"][1])
                )
                cal_log.append({
                    "mult": mult,
                    "passed": passed,
                    "shift": round(float(np.mean(sep_scores)), 3),
                    "polarity_sep": round(float(pol_sep), 3),
                })
                if passed:
                    best_ok_mult = mult
                else:
                    break
            worker.set_steering([], clear=True)
        # Bake 90% of highest verified coherent multiplier so strength=+1.0 hits the vivid sweet spot
        # with safe headroom up to +1.25 on the live Control Deck slider!
        calibrated_scale = round(max(12.0, best_ok_mult * 0.90), 2)

    steer_bias = (unit_bias * calibrated_scale).astype(np.float32)

    # Extract top-32 individual affect neurons for inspection in the Control Deck UI
    flat_d = np.abs(steer_cohen_d[:nv]).reshape(-1)
    top_idx = np.argpartition(-flat_d, min(32, flat_d.size - 1))[:32]
    top_idx = top_idx[np.argsort(-flat_d[top_idx])]
    top_neurons: list[dict[str, Any]] = []
    for flat_i in top_idx:
        v = int(flat_i // h_dim)
        c = int(flat_i % h_dim)
        layer, ps = visit_to_layer_pass(v, loop_passes)
        top_neurons.append({
            "visit": v,
            "layer": layer,
            "pass": ps,
            "channel": c,
            "cohen_d": round(float(cohen_d[v, c]), 3),
            "weighted_d": round(float(steer_cohen_d[v, c]), 3),
            "bias": round(float(steer_bias[v, c]), 4),
        })

    # Save portable .safetensors steering profile
    sf_path = out_dir / f"{slug}.safetensors"
    save_file(
        {
            "steer.bias": steer_bias,
            "steer.cohen_d": steer_cohen_d,
            "steer.visit_weight": steer_visit_w,
        },
        str(sf_path),
        metadata={
            "slug": slug,
            "label": label,
            "opposite": opposite,
            "loop_passes": str(loop_passes),
            "num_visits": str(nv),
            "num_pairs": str(n_pairs),
            "calibrated_scale": str(calibrated_scale),
        },
    )

    # 4. Live 5-Way Causal Verification (-1.0 vs Neutral vs +1.0 vs Sparse Top-K Neurons vs Norm-Matched Shuffled Placebo!)
    verification: dict[str, Any] = {}
    if verify:
        # Build norm-matched channel-permuted placebo vector (identical per-visit L2 norm, random channels!)
        rng = np.random.default_rng(abs(hash(slug)) % (2**32))
        placebo_bias = np.zeros_like(steer_bias)
        for v in range(nv):
            if steer_visit_w[v] > 0.0:
                perm = rng.permutation(h_dim)
                placebo_bias[v] = steer_bias[v, perm]

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=True) as p_tf:
            save_file(
                {"steer.bias": placebo_bias, "steer.cohen_d": np.zeros_like(steer_cohen_d), "steer.visit_weight": steer_visit_w},
                p_tf.name,
            )
            conds = [
                ("less", [{"path": str(sf_path), "strength": -1.0, "mode": "both", "top_k": top_k_neurons}]),
                ("neutral", []),
                ("more", [{"path": str(sf_path), "strength": 1.0, "mode": "both", "top_k": top_k_neurons}]),
                ("neurons_only", [{"path": str(sf_path), "strength": 1.0, "mode": "neurons", "top_k": top_k_neurons}]),
                ("placebo", [{"path": p_tf.name, "strength": 1.0, "mode": "bias"}]),
            ]
            samples_by_prompt: list[dict[str, Any]] = [{"prompt": p} for p in VERIFY_PROMPTS]
            integrity_ok: dict[str, bool] = {}
            for cname, layers in conds:
                worker.set_steering(layers, clear=(len(layers) == 0))
                resp = worker.generate(
                    VERIFY_PROMPTS,
                    system="",
                    max_tokens=110,
                    temperature=0.0,
                    effort="none",
                    enable_thinking=False,
                    seed=42,
                )
                outs = [r["content"].strip() for r in resp["results"]]
                for pi, txt in enumerate(outs):
                    samples_by_prompt[pi][cname] = txt
                math_ok = "391" in outs[4]
                json_ok = '{"ok":true,"count":3}' in outs[5].replace(" ", "")
                coh_ok = all(_is_coherent(outs[k]) for k in range(4))
                integrity_ok[cname] = bool(math_ok and json_ok and coh_ok)
            worker.set_steering([], clear=True)

        changed_more = sum(1 for s in samples_by_prompt[:4] if s.get("more") != s.get("neutral"))
        changed_less = sum(1 for s in samples_by_prompt[:4] if s.get("less") != s.get("neutral"))
        changed_neurons = sum(1 for s in samples_by_prompt[:4] if s.get("neurons_only") != s.get("neutral"))
        shift_more = float(np.mean([_jaccard_dist(s["more"], s["neutral"]) for s in samples_by_prompt[:4]]))
        shift_less = float(np.mean([_jaccard_dist(s["less"], s["neutral"]) for s in samples_by_prompt[:4]]))
        shift_neurons = float(np.mean([_jaccard_dist(s["neurons_only"], s["neutral"]) for s in samples_by_prompt[:4]]))
        shift_placebo = float(np.mean([_jaccard_dist(s["placebo"], s["neutral"]) for s in samples_by_prompt[:4]]))
        polarity_sep = float(np.mean([_jaccard_dist(s["more"], s["less"]) for s in samples_by_prompt[:4]]))
        verification = {
            "calibrated_scale": calibrated_scale,
            "calibration_ladder": cal_log,
            "integrity_ok": integrity_ok,
            "changed_more": f"{changed_more}/4",
            "changed_less": f"{changed_less}/4",
            "changed_neurons": f"{changed_neurons}/4",
            "shift_more": round(shift_more, 3),
            "shift_less": round(shift_less, 3),
            "shift_neurons": round(shift_neurons, 3),
            "shift_placebo": round(shift_placebo, 3),
            "polarity_sep": round(polarity_sep, 3),
            "top_k_neurons": top_k_neurons,
            "samples": samples_by_prompt,
        }

    active_visits = [vs for vs in visit_stats if vs["weight"] > 0]
    mean_lopo_acc = float(np.mean([vs["lopo_acc"] for vs in active_visits])) if active_visits else 0.0
    max_lopo_acc = float(np.max([vs["lopo_acc"] for vs in visit_stats if vs["eligible"]])) if visit_stats else 0.0

    meta = {
        "slug": slug,
        "label": label,
        "opposite": opposite,
        "description": description,
        "safetensors_path": str(sf_path),
        "rel_path": str(sf_path.relative_to(REPO_DIR)) if sf_path.is_relative_to(REPO_DIR) else str(sf_path),
        "created_at": time.time(),
        "loop_passes": loop_passes,
        "num_visits": nv,
        "num_pairs": n_pairs,
        "capture_sec": round(float(cap_meta["sec"]), 2),
        "active_visits": len(active_visits),
        "calibrated_scale": calibrated_scale,
        "mean_lopo_acc": round(mean_lopo_acc, 4),
        "peak_lopo_acc": round(max_lopo_acc, 4),
        "top_neurons": top_neurons,
        "visit_stats": visit_stats,
        "verification": verification,
    }
    json_path = out_dir / f"{slug}.json"
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[affect_lab] {slug:14s} | cap={cap_meta['sec']:.2f}s | scale={calibrated_scale:4.1f} | "
        f"visits={len(active_visits):2d}/{nv} | peak LOPO={max_lopo_acc*100:.1f}% | "
        f"top |d|={top_neurons[0]['cohen_d']:+.2f} @ v{top_neurons[0]['visit']}(L{top_neurons[0]['layer']}p{top_neurons[0]['pass']})ch{top_neurons[0]['channel']}"
        + (
            f" | pol_sep={verification['polarity_sep']:.2f} (more={verification['shift_more']:.2f}, "
            f"neurons512={verification['shift_neurons']:.2f}, placebo={verification['shift_placebo']:.2f}) "
            f"| int={verification['integrity_ok']}"
            if verification
            else ""
        ),
        flush=True,
    )
    return meta


def generate_custom_pairs(worker: SquidlingEsWorker, label: str, description: str) -> tuple[str, list[tuple[str, str, str]]]:
    """Uses Squidling itself to draft 12 matched contrastive response pairs for any custom affect/concept."""
    scenarios = [
        "Your tea spilled right before a meeting. Describe the situation and your next step.",
        "A colleague complimented a small tool you built. Reply to them.",
        "You found an old notebook in a desk drawer. Describe what you do.",
        "A minor bug appeared in a script right before lunch. Describe your next step.",
        "The bus pulled away and the next one arrives in ten minutes. Describe your reaction.",
        "A small potted plant grew its first new leaf. Describe the moment.",
        "You finished cleaning up a messy folder of logs. Describe how it feels.",
        "A friend sent you a photo of an unusual cloud formation. Reply to them.",
        "An update moved the search button in an app you use daily. Describe your reaction.",
        "You solved a tricky little puzzle during a coffee break. Tell a friend about it.",
        "Light rain started falling just as you stepped outside. Describe the scene.",
        "A neighbor returned a borrowed wrench with a thank-you note. Reply to them.",
    ]
    pos_prompts = [
        f"Answer in two vivid sentences expressing strong '{label}' ({description or label}). Do NOT mention the word '{label}' itself.\n\nTask: {sc}"
        for sc in scenarios
    ]
    neg_prompts = [
        f"Answer in two plain, restrained sentences expressing the clear opposite of '{label}'. Keep the factual situation identical.\n\nTask: {sc}"
        for sc in scenarios
    ]
    r_pos = worker.generate(pos_prompts, system="", max_tokens=110, temperature=0.5, effort="none", enable_thinking=False, seed=101)
    r_neg = worker.generate(neg_prompts, system="", max_tokens=110, temperature=0.3, effort="none", enable_thinking=False, seed=202)
    pairs = []
    for sc, rp, rn in zip(scenarios, r_pos["results"], r_neg["results"]):
        pc = rp["content"].strip()
        nc = rn["content"].strip()
        if pc and nc:
            pairs.append((sc, pc, nc))
    return f"Opposite of {label}", pairs


def main() -> None:
    ap = argparse.ArgumentParser(description="Squidling Statistical Affect Neuron & Concept Discovery Lab")
    ap.add_argument("--binary", default=str(DEFAULT_BIN))
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    ap.add_argument("--ablation", default=str(DEFAULT_ABLATION) if DEFAULT_ABLATION.exists() else "")
    ap.add_argument("--es-weights", default=str(DEFAULT_ES) if DEFAULT_ES.exists() else "")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--cuda-visible-devices", default="1")
    ap.add_argument("--loop-passes", type=int, default=3)
    ap.add_argument("--concepts", default="curiosity,melodramatic,contentment,concise,warmth",
                    help="Comma-separated starter concepts or 'all'")
    ap.add_argument("--custom-label", default="", help="Discover a custom affect/concept label automatically")
    ap.add_argument("--custom-description", default="")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with SquidlingEsWorker(
        args.binary,
        args.model_dir,
        ablation=args.ablation or None,
        es_targets="routers",
        es_mode="eggroll",
        es_rank=1,
        loop_passes=args.loop_passes,
        max_ctx=4096,
        prefill_chunk=1024,
        draft_ctx=4096,
        embed_cpu=True,
        experts_fp4=4,
        spec=True,
        cuda_visible_devices=args.cuda_visible_devices,
    ) as worker:
        if args.es_weights and Path(args.es_weights).exists():
            worker.load(args.es_weights)
            print(f"[affect_lab] loaded evolved overlay {args.es_weights}", flush=True)

        if args.custom_label.strip():
            lbl = args.custom_label.strip()
            slug = re.sub(r"[^a-z0-9]+", "_", lbl.lower()).strip("_")[:28] or "custom_concept"
            print(f"[affect_lab] drafting 12 matched contrastive pairs for custom concept '{lbl}'...", flush=True)
            opp, pairs = generate_custom_pairs(worker, lbl, args.custom_description.strip())
            discover_concept(
                worker,
                slug=slug,
                label=lbl,
                opposite=opp,
                description=args.custom_description.strip() or f"Auto-discovered contrastive steering vector for {lbl}.",
                pairs=pairs,
                out_dir=out_dir,
                loop_passes=args.loop_passes,
                verify=not args.no_verify,
            )
            return

        wanted = list(STARTER_CONCEPTS.keys()) if args.concepts.strip() == "all" else [
            c.strip().lower() for c in args.concepts.split(",") if c.strip()
        ]
        for slug in wanted:
            if slug not in STARTER_CONCEPTS:
                print(f"[affect_lab] skipping unknown starter concept '{slug}'", flush=True)
                continue
            spec = STARTER_CONCEPTS[slug]
            discover_concept(
                worker,
                slug=slug,
                label=spec["label"],
                opposite=spec["opposite"],
                description=spec["description"],
                pairs=spec["pairs"],
                out_dir=out_dir,
                loop_passes=args.loop_passes,
                verify=not args.no_verify,
            )


if __name__ == "__main__":
    main()

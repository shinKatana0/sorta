-- Sorta: index schema.
PRAGMA journal_mode = WAL;
PRAGMA user_version = 31;

CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,            -- absolute POSIX path
    size INTEGER NOT NULL,
    mtime REAL NOT NULL,
    ext TEXT NOT NULL,
    media_type TEXT NOT NULL,             -- photo | raw | video
    hash TEXT,
    hash_algo TEXT,                       -- blake3 | sha256
    phash TEXT,
    taken_at TEXT,                        -- ISO 8601, local capture time
    taken_at_source TEXT,                 -- exif | filename | mtime
    taken_at_confidence TEXT,             -- high | medium | low
    gps_lat REAL,
    gps_lon REAL,
    camera_make TEXT,
    camera_model TEXT,
    width INTEGER,
    height INTEGER,
    orientation INTEGER,                  -- EXIF 274: 1..8, NULL if absent (v2)
    not_personal INTEGER NOT NULL DEFAULT 0, -- 1 = not personal media (movie/series,
    --                                          F17-video-guard, v5): sorted
    --                                          into _Unsorted/not_personal
    dup_of INTEGER REFERENCES files(id),  -- NULL = canonical instance
    error TEXT,                           -- processing error text, NULL if ok
    indexed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_files_hash ON files(hash);
CREATE INDEX IF NOT EXISTS idx_files_taken ON files(taken_at);
CREATE INDEX IF NOT EXISTS idx_files_dup ON files(dup_of);

-- Phase 2 (owner: F2-geo)
CREATE TABLE IF NOT EXISTS places (
    file_id INTEGER PRIMARY KEY REFERENCES files(id),
    country TEXT,                         -- ISO cc (RU)
    country_name TEXT,                    -- v10 (online): full country name from Nominatim in the config language; offline NULL (name from i18n.country by cc)
    region TEXT,                          -- DEPRECATED (G2 does not write it; NULL) — kept, dropped later
    city TEXT,                            -- canonical name (asciiname/en) for --where/CSV/landmark fallback
    city_geonameid INTEGER,               -- G2: city geonameid (GeoNames), NULL for landmark/unknown
    district_geonameid INTEGER,           -- G2: district geonameid, NULL if none/landmark
    district_name TEXT,                   -- G2b (online): district name from Nominatim; offline NULL (district from geonameid)
    confidence TEXT NOT NULL,             -- exact_gps | session_inferred | trip_inferred (F85a) | path_inferred (F85c) | visual | unknown
    updated_at TEXT NOT NULL
);

-- Phase 3 (owner: F3-faces)
CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES files(id),
    bbox TEXT NOT NULL,                   -- JSON [x1,y1,x2,y2]
    embedding BLOB NOT NULL,              -- float32 ArcFace
    cluster_id INTEGER
);
CREATE TABLE IF NOT EXISTS face_clusters (
    id INTEGER PRIMARY KEY,
    label TEXT,                           -- person name, NULL until named
    merged_into INTEGER REFERENCES face_clusters(id)
);
CREATE INDEX IF NOT EXISTS idx_faces_file ON faces(file_id);
CREATE INDEX IF NOT EXISTS idx_faces_cluster ON faces(cluster_id);

-- v29 (F212): what the clusters in `face_clusters` are an answer TO — so that a run with
-- nothing new to cluster can tell that they are still the answer and leave them alone.
--
-- Clustering is a WHOLE-COLLECTION operation: HDBSCAN reads every embedding and returns a
-- partition of all of them, so there is nothing per-file to mark and exactly one fact to
-- store. Hence one row, pinned by `CHECK (id = 1)` — a second row would mean two answers
-- to a question that has one.
--
-- `fingerprint` is `hdbscan#<digest>`, the device `frame_quality.source` and
-- `landmark_checks.model` already use: the answer is kept next to a digest of the QUESTION,
-- so a changed question invalidates the answer by itself and nobody has to remember to
-- empty a table by hand. What goes into the digest is `faces._cluster_fingerprint` —
-- the set of faces, the thresholds that decide the partition, and a version constant that
-- is raised by hand when the splitting code changes meaning.
--
-- A missing row means "never clustered, or a database from before this table": the run
-- clusters, exactly as every run did before. It is never read as "up to date".
--
-- NOT a cache of the clusters themselves: the clusters live in `face_clusters` and
-- `faces.cluster_id` as they always have. This row only says whether recomputing them
-- would produce anything new. Manual work on clusters (a name, a merge, a split) moves
-- none of the inputs, so it does not touch this row and cannot be undone by it.
CREATE TABLE IF NOT EXISTS cluster_state (
    id INTEGER PRIMARY KEY CHECK (id = 1), -- one clustering, one row
    fingerprint TEXT NOT NULL,             -- hdbscan#<digest> — see faces._cluster_fingerprint
    updated_at TEXT NOT NULL
);

-- Phase 4 (owner: F4-events)
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT NOT NULL,
    place_city TEXT,
    name TEXT NOT NULL,
    name_is_manual INTEGER NOT NULL DEFAULT 0, -- a manual name survives recomputation
    origin TEXT NOT NULL DEFAULT 'auto'        -- auto | manual: manual events (events add,
                                               -- v4) are not recreated by recomputation, only
                                               -- their date-range files are reattached
);
CREATE TABLE IF NOT EXISTS event_files (
    event_id INTEGER NOT NULL REFERENCES events(id),
    file_id INTEGER NOT NULL REFERENCES files(id),
    PRIMARY KEY (event_id, file_id)
);

-- Phase 5 (owner: F6-naming, v3): photo/junk classification
CREATE TABLE IF NOT EXISTS media_class (
    file_id INTEGER PRIMARY KEY REFERENCES files(id),
    verdict TEXT NOT NULL,                -- photo | screenshot | meme | document
    source TEXT NOT NULL,                 -- which signal decided: heuristic | clip | ocr | vlm
    score REAL,                           -- classifier confidence, NULL for heuristics
    updated_at TEXT NOT NULL,
    -- v11: which TIER processed the row (heuristic | clip | vlm). Distinct from
    -- `source`: a file the vlm tier deliberately skipped (the gate judged it a clear
    -- personal photo) still keeps source='clip' but was fully handled by tier='vlm'.
    -- Conflating the two made every run reclassify the whole collection.
    tier TEXT
);

-- v15 (F113): per-frame quality signals, each taken with the CHEAPEST tool that can
-- answer it — the laplacian for sharpness, the junk stage's own CLIP call for pets, and
-- the VLM only for what neither of them decides. One row per canonical photo the frame
-- quality stage touched.
--
-- NULL MEANS "NOT ASKED", NOT "NO". The distinction is the whole point of the nullable
-- columns: a consumer that reads a NULL `eyes_open` as "eyes closed" would throw away
-- frames nobody ever looked at. Only `source` is NOT NULL — a row exists exactly because
-- some tier processed it.
CREATE TABLE IF NOT EXISTS frame_quality (
    file_id INTEGER PRIMARY KEY REFERENCES files(id),
    sharpness REAL,                       -- variance of the laplacian over the shared
    --                                       preview, at a FIXED resolution (the number is
    --                                       scale-dependent — see features.sharpness_max_edge).
    --                                       NULL = the frame did not decode.
    pet TEXT,                             -- 'animal' when pet_score reached
    --                                       features.pet_threshold; NULL = below it, or
    --                                       features.pets is off (then pet_score is NULL too).
    --                                       F122: it used to be cat | dog | pet. The three
    --                                       prompts still run — they are the ensemble the
    --                                       threshold was calibrated on — but WHICH of them
    --                                       won is not recorded, because on a labelled sample
    --                                       the binary call was 92% right and the class
    --                                       assignment was not (drawn cats, plush toys and
    --                                       fur coats all landed as a species).
    pet_score REAL,                       -- the pet-group CLIP score, written whether or not
    --                                       it reached the threshold (so a threshold can be
    --                                       re-measured without a new pass)
    -- v17 (F130): what the VLM answered about this frame — real | depiction | none — when
    -- the pet score put it past features.pet_candidate_threshold and features.pets_verify
    -- was on. NULL means NOT ASKED, here as everywhere in this table: below the candidate
    -- threshold, the check switched off, the model unavailable, or an answer that did not
    -- parse. The column is what keeps a rejected frame distinguishable from an unasked one
    -- — without it every later run would re-ask the ~500 frames the model already turned
    -- down, at 0.78 s each, and the interface would have nothing to explain a removed
    -- label with. `pet` above is the DECISION: 'animal' when pet_vlm = 'real', or when
    -- pet_vlm IS NULL and pet_score >= features.pet_threshold.
    pet_vlm TEXT,
    eyes_open INTEGER,                    -- RETIRED by F186, and NULL on every row written
    --                                       since. It held the VLM answer: 1 | 0 | NULL (not
    --                                       asked, or the answer did not parse — never
    --                                       guessed as 0), kept only where a face was
    --                                       detected (F121), because the model answers it on
    --                                       cats otherwise.
    --                                       F179 replaced what read it: the slice that used
    --                                       to select on this column selects on
    --                                       `eye_openness` below — 62% precision at 48%
    --                                       recall against this column's 60% at 9%, and no
    --                                       model call at all — and F186 then stopped the
    --                                       question being asked. The answers a run already
    --                                       collected are left where they are: they are the
    --                                       only ones a person checked by eye.
    has_subject INTEGER,                  -- RETIRED by F177, always NULL — the v26 migration
    --                                       emptied the 6 111 answers the one live run
    --                                       collected. Looked at by eye, the 212 frames it
    --                                       called subjectless were ordinary photographs, so
    --                                       the signal separated nothing. Same fate and same
    --                                       reasoning as is_accidental below.
    is_accidental INTEGER,                -- RETIRED by F122, always NULL. The question was
    --                                       right 5% of the time on a labelled sample. The
    --                                       column stays because NULL already means "not
    --                                       asked", which is the truth, and dropping a column
    --                                       in SQLite costs a table rebuild.
    -- v20 (F140): how much this frame looks like a screenshot, a photographed screen or a
    -- receipt RATHER THAN a photograph — max(similarity to the junk prompts) minus
    -- max(similarity to the photograph prompts), over the stored CLIP vector (F128). It
    -- costs no model pass: the vector is on disk and the prompts are a few lines of text.
    --
    -- IT IS NOT A VERDICT AND MUST NEVER BE READ AS ONE. Measured by eye on the live
    -- collection: above +0.05 the frames are junk outright (93 of them), but the band
    -- +0.02..+0.05 still holds ~17% real photographs, so applying the score directly would
    -- throw ~150 living pictures out of the city layout — the F130 lesson about a signal
    -- of 80-85% accuracy applied where the baseline is higher. What the score does is
    -- SELECT: a frame above features.junk_rescue_threshold is shown to the VLM, which has a
    -- real verdict rather than a resemblance. NULL = not computed (features.junk_rescue
    -- off, or no row in clip_embeddings for this frame).
    junk_score REAL,
    -- v24 (F155): the same laplacian, measured INSIDE the face boxes of this frame — the
    -- one signal that moved the blur filter. `sharpness` above answers "how much detail is
    -- in this frame", which is not the same question as "is it in focus": a detailed sharp
    -- street and a smooth blurred face give the same number, and the filter built on it
    -- caught 2 of 33 blurred frames on a hand-checked sample of 200 (6% recall). Measured
    -- on a face — an object whose content is CONSTANT across frames, so the number IS
    -- comparable — the same 200-frame sample gives 62% at a threshold of 200 against 15%
    -- for the whole frame at 300, for a comparable count of frames flagged.
    --
    -- IT RANKS, IT DOES NOT JUDGE. Precision is ~25% at every threshold measured: three of
    -- four flagged frames are not blurred. It is there to lift candidates to the top of
    -- the blur list, and there is no threshold in this stage that acts on it.
    --
    -- NULL = not measured, as everywhere in this table: no face on the frame (two thirds
    -- of the collection — landscapes and objects are not covered by this signal at all),
    -- the faces stage never ran, or the crop came out below the minimum size the laplacian
    -- is worth computing over. Several faces -> the SHARPEST one: if any face in the frame
    -- is in focus, the shot was taken properly.
    face_sharpness REAL,
    -- v27 (F179): how open the eyes of the largest face are — the height of the eye
    -- opening over its width, off the 106-point contour of `2d106det`, measured on the
    -- same preview `face_sharpness` above is taken from. Geometry, not a model's opinion:
    -- the number is arithmetic over contour points, and it is what replaced the VLM
    -- question this table used to carry (`eyes_open`, retired at 60% precision and 9%
    -- recall for 92 minutes a run). On the SAME 249 hand-labelled frames the VLM was
    -- judged on, the threshold this is read against gives 62% precision at 48% recall —
    -- five times the recall at slightly better precision, and the population it points at
    -- is ~948 frames, 15.6% of everything with a face in it.
    --
    -- IT RANKS, IT DOES NOT JUDGE, and at 62% precision that is not a formality: one in
    -- three frames of the slice has its eyes open. `features.eye_openness_max` orders the
    -- list and opens it to a window; nothing in this stage deletes or reclassifies by it.
    --
    -- SMALL MEANS CLOSED — the one column here where a LOWER number is the interesting
    -- one. Several faces -> the LARGEST one, and only that one: a frame where somebody in
    -- the background blinked is not a portrait with closed eyes (the mirror of the rule
    -- `face_sharpness` uses, and for the same reason — each picks the face the shot is
    -- about).
    --
    -- NULL = not measured, as everywhere in this table: no face on the frame, the faces
    -- stage never ran, the crop came out below the minimum the contour is worth fitting
    -- to, or the 106-point model was not available on this machine.
    eye_openness REAL,
    source TEXT NOT NULL,                 -- classic | clip | vlm — WHICH TIER processed the
    --                                       row, and with it the incrementality marker (the
    --                                       F68 lesson, one column that means the tier)
    updated_at TEXT NOT NULL
);

-- v16 (F128): the CLIP vector of a canonical photograph, kept instead of thrown away.
-- The junk stage computes one for every frame it looks at, reads three scores off it and
-- used to discard it — so every feature of that class (search by words, an album from a
-- query, scene clustering, "frames like this one") began with a full CLIP pass over the
-- collection. This table is that pass, already paid for.
--
-- A table of its own and not a column on `files`: the data is bulky and optional, and
-- `files` is read by everything.
--
-- `model` IS THE FEATURE, not decoration. Vectors from different models are not
-- comparable, and a vector without a record of what produced it is rubbish that looks
-- like data — a search over it returns plausible nonsense and nobody can tell why. So the
-- row carries what computed it, and a mismatch with the current config means RECOMPUTE,
-- never use (the same rule the F120 prompt fingerprint follows).
--
-- `vec` is L2-NORMALIZED FLOAT32, little-endian (`dim` numbers, 4 bytes each) — the same
-- wire format `faces.embedding` uses. Normalized so cosine similarity is a dot product and
-- no consumer has to renormalize per query.
--
-- FLOAT16 IS SETTLED: DO NOT CONVERT. It is the obvious saving — the table halves, ~30 MB
-- instead of ~61 for 19 753 photos, ~461 MB instead of ~922 at 300 000 — and it has been
-- measured twice, from both ends, and rejected both times.
--
-- (1) Ranking (F128, tests/test_clip_embeddings.py): over 256 unit vectors of the real
--     width, 18 of 20 queries come back in a different order in half precision. Repeated
--     on the 19 753 REAL vectors (which cluster far tighter than random ones): 137 of 200
--     queries reorder inside the top 50 — but the first result never changed once, and
--     every reordered pair sits within 2.1e-04 of a cosine of its neighbour, none above
--     1e-3. So on its own this objection is weak: nothing a person would notice moves.
--
-- (2) SPEED, and this is the one that decides it. numpy has no native float16 matmul: it
--     upcasts the whole matrix on EVERY query, so the saved memory is paid for by doing
--     the work twice. Measured on this machine over 19 753 vectors:
--
--         float32   0.9 ms per query,  61 MB   ->  300 000 photos:   14 ms,  922 MB
--         float16  70.2 ms per query,  30 MB   ->  300 000 photos: 1066 ms,  461 MB
--
--     78x slower. Half a gigabyte of RAM against a full second of latency on every
--     keystroke of a search — and latency is the only reason this table exists at all.
--
-- The trap is that (1) alone reads like "a fifth-decimal reordering, who cares, put it
-- back to float16". Whoever thinks that will be right about the ranking and will still
-- make the search unusable. Storage is 38% of the database (61 MB of 160) — the cheapest
-- of the three costs, not the one to optimise.
--
-- Population: canonical photographs, the same as `frame_quality` and for the F120 reason
-- — the embedding of a screenshot is noise in a search over personal photos. A frame CLIP
-- was never run on (a heuristics-only run) has no row: NULL does not happen here, the row
-- simply is not there.
CREATE TABLE IF NOT EXISTS clip_embeddings (
    file_id INTEGER PRIMARY KEY REFERENCES files(id),
    model TEXT NOT NULL,                  -- "<open_clip model>/<weights>" — see above
    dim INTEGER NOT NULL,                 -- numbers in `vec` (768 for ViT-L-14)
    vec BLOB NOT NULL,                    -- dim x float32, little-endian, L2-normalized
    updated_at TEXT NOT NULL
);

-- v22 (F141): the SEARCH index — a second vector per photograph, from a different model,
-- and a table of its own rather than a second model in the one above.
--
-- Why the search side needs its own vector at all. `ViT-L-14` is accurate in English and
-- useless in Russian: over 217 hand-labelled judgements on 8 concepts it gives 22% at
-- top-5 against 98% for `xlm-roberta-base-ViT-B-32`, and four of the eight concepts
-- (cake, food, mountains, children) return NOTHING — that is not "worse", it does not
-- work. The multilingual model matches L14 in English too (95% against 98% at top-5,
-- three points on forty judgements), so the smaller image tower costs nothing measurable.
--
-- Why not simply swap the model, which would be free. Because `clip_embeddings` is not a
-- search index: the landmark threshold 0.85 with corroboration (F75), the animal threshold
-- 0.70 (F122), the cascade selection at 0.50 (F130) and the junk classification are all
-- CALIBRATED ON THAT MODEL'S NUMBERS. Changing it invalidates every one of those
-- measurements at once — weeks of work and several labelled samples — to save one CLIP
-- pass. So L14 stays the CLASSIFICATION model and search gets a vector of its own.
--
-- The price is stated rather than hidden: a second CLIP pass over the same previews
-- (19 753 frames in 635 s on the machine this was measured on, ~10.5 minutes) and ~40 MB
-- per 20 000 photographs — 512 dimensions against L14's 768. That is why
-- `features.search_index` is OFF by default: an extra pass is something a person switches
-- on knowingly.
--
-- Two tables and not one row per (file, model), because the two vectors have nothing in
-- common but a file_id: they are written by different passes, they go stale for different
-- reasons, and the classification side must not be able to lose a row to a search-side
-- migration. Everything else here is `clip_embeddings`' own arrangement and for its own
-- reasons: `model` written always (a vector that does not say what computed it is rubbish
-- that looks like data — a mismatch means RECOMPUTE, never use), float32 little-endian
-- L2-normalized (see the FLOAT16 IS SETTLED note above; the argument is about numpy and
-- the wire format, not about which model filled the table), and the F120 population of
-- canonical photographs only.
CREATE TABLE IF NOT EXISTS search_embeddings (
    file_id INTEGER PRIMARY KEY REFERENCES files(id),
    model TEXT NOT NULL,                  -- "<open_clip model>/<weights>" — see above
    dim INTEGER NOT NULL,                 -- numbers in `vec` (512 for ViT-B-32)
    vec BLOB NOT NULL,                    -- dim x float32, little-endian, L2-normalized
    updated_at TEXT NOT NULL
);

-- v23 (F154): what the OBJECT DETECTOR saw on a frame — the classes, their confidence and
-- their boxes. One row per frame the detector was actually run on, and the row IS the
-- incrementality marker: no row means "never examined", a row with `label` NULL means
-- "examined, nothing found". Those two are different facts, and conflating them would
-- have every later run pay 83.8 ms again for each frame the detector already turned down.
--
-- WHY THE CLASSES AND THE BOXES ARE KEPT AND NOT JUST "AN ANIMAL". `frame_quality.pet`
-- holds one value on purpose (F122: the binary call was 92% right on a labelled sample and
-- the species assignment was not — for CLIP). A detector is the other way round: it
-- answers WHICH animal and WHERE, and that is the only place either fact could come from.
-- Slices like "cats" apart from "dogs" — closed by F122 because CLIP could not tell them
-- apart — are a query over this table, and re-choosing `features.detector_threshold`
-- is a query over it too, because every box is stored with the score that produced it.
--
-- POPULATION: the candidates a query over `clip_embeddings` selects (the top
-- `features.detector_candidates` by resemblance to the animal prompts), inside the F120
-- population of canonical photographs. There is no code path that runs the detector over
-- the whole collection: at 83.8 ms per frame that is 30.8 minutes over 22 096 photographs
-- for a signal that earns its keep on one slice, and the candidate list is what turns it
-- into ~3 minutes.
--
-- `label` is the BEST animal class of the frame (the highest-scoring box at or above the
-- threshold in force when it ran); `boxes` holds every animal box above the storage floor,
-- JSON, best first, so a threshold can be re-chosen without a new pass. `model` is the
-- detector that produced them — a mismatch with the current config means RE-EXAMINE, never
-- use, the same rule `clip_embeddings.model` follows.
CREATE TABLE IF NOT EXISTS detections (
    file_id INTEGER PRIMARY KEY REFERENCES files(id),
    label TEXT,                           -- cat | dog | bird | ... ; NULL = nothing found
    score REAL,                           -- the confidence of that box; NULL with the label
    boxes TEXT NOT NULL,                  -- JSON [[label, score, x1, y1, x2, y2], ...]
    model TEXT NOT NULL,                  -- the detector — the incrementality marker
    updated_at TEXT NOT NULL
);

-- v18 (F132): which frame of a near-duplicate group is worth keeping — a RECOMMENDATION
-- and nothing else. Nothing here deletes, moves or marks a file; the only table that
-- records a DECISION about a duplicate is `dedup_choice` below, and it is written by the
-- user's hand alone. The two tables are deliberately separate for exactly that reason.
--
-- `group_key` IS THE PRIMARY KEY BECAUSE GROUPS HAVE NO ID. They are not stored anywhere:
-- `dedup.near_duplicate_groups` recomputes them on every call with a union-find over the
-- pHashes, so there is no stable identifier to reference and no row that could own one.
-- The key is a sha1 over the SORTED file ids of the group, which makes it self-invalidating:
-- add a frame to the burst or delete one from it and the group hashes to something else, so
-- the stored answer is not found and the question is asked again about the group that
-- actually exists now. The same device as the F120 prompt fingerprint, and here it is the
-- only way to tie an answer to a group at all.
--
-- `source` says WHO chose: `sharpness` — the ranking the interface has always used (the
-- laplacian inside a group, where it is finally comparable, then resolution and size), or
-- `vlm#<fingerprint>` — the model, with the fingerprint of the question it was asked.
-- The fingerprint is what makes a prompt edit invalidate the answers it produced, and the
-- distinction is what lets the interface say which of the two suggested this frame instead
-- of asking the user to trust a star.
CREATE TABLE IF NOT EXISTS group_keeper (
    group_key TEXT PRIMARY KEY,           -- sha1 of the sorted file ids of the group
    keeper_id INTEGER NOT NULL REFERENCES files(id),
    source TEXT NOT NULL,                 -- sharpness | vlm#<prompt fingerprint>
    updated_at TEXT NOT NULL
);

-- v20 (F131): what the local VLM answered about a landmark CLIP proposed.
--
-- The stage writes ONLY into `places`, and only when a match survives; a proposal it
-- threw away used to leave no trace at all. That cost twice over. A rejected frame stays
-- `confidence='unknown'`, so the next run selects it again, proposes the same landmark
-- again and pays for the same VLM question again (the F130 loss, in a stage where one
-- question is ~0.8 s). And the SCORE that produced the proposal was nowhere either, which
-- is why the size of the uncertainty band could not be answered with a query and had to
-- be re-measured by `scripts/measure_landmarks.py --probe`.
--
-- One row per (file, proposed landmark): the question asked is about that pair, and CLIP
-- proposing a different landmark next time is a different question rather than a stale
-- answer. `model` carries the runtime AND the fingerprint of the question ("<model>#<8
-- hex>"), the group_keeper device above — editing the prompt has to invalidate the
-- answers it produced, and nobody should have to remember to empty a table by hand.
--
-- NOT a place: this table never decides where a file goes. It records what was asked and
-- what came back; F75 corroboration still has the last word over every confirmation.
CREATE TABLE IF NOT EXISTS landmark_checks (
    file_id INTEGER NOT NULL REFERENCES files(id),
    landmark TEXT NOT NULL,               -- the proposed landmark's name, as in the list
    score REAL,                           -- the CLIP probability that proposed it
    verdict TEXT NOT NULL,                -- confirmed | rejected
    model TEXT NOT NULL,                  -- <vlm model>#<prompt fingerprint>
    updated_at TEXT NOT NULL,
    PRIMARY KEY (file_id, landmark)
);

-- v23 (F149): a frame the user asked a model to redraw, and the frame it was made from.
--
-- The copy is an ORDINARY MEMBER OF THE COLLECTION — it has its own `files` row, it goes
-- into the layout, into the slices and into albums. That was the decision (2026-08-02)
-- over the cheaper alternative of a service folder known only to one tab: the moment a
-- copy "appears right there and can be kept", keeping it has to mean the same thing it
-- means for every other photograph, or a person looks for it in the album where they put
-- it and does not find it.
--
-- Which is exactly why this table exists. A restored frame is a near-duplicate of its
-- source BY CONSTRUCTION: without a record of that, the next `phash` run would show the
-- pair as a new duplicate to sort out, and a person would keep sorting out pairs they
-- created themselves. `dedup.near_duplicate_groups` leaves every file_id listed here out
-- of its groups — a derived file is not a duplicate to decide about, the decision was
-- taken when it was made. The other option offered (put it in a group with the decision
-- already taken) would mean writing `dedup_choice` from a stage, and that table is the
-- user's own hand alone.
--
-- The link is STORED and not guessed from the name: `…_restored.jpg` is what the file is
-- called today, and a name is the first thing a person changes.
--
-- `model` is part of the identity of a copy, not decoration: it is what makes pressing
-- the button twice return the copy that exists instead of making a second one, and what
-- keeps a copy from a different model distinguishable from it.
CREATE TABLE IF NOT EXISTS restored_files (
    file_id INTEGER PRIMARY KEY REFERENCES files(id),      -- the COPY
    source_file_id INTEGER NOT NULL REFERENCES files(id),  -- the frame it was made from
    model TEXT NOT NULL,                  -- `features.restore_model` as it stood then
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_restored_source ON restored_files(source_file_id);

-- v7 (U3): user decisions on near-duplicates from the web app (sorta ui).
-- action='to_delete' — the sorter (U3b) moves the file into the _delete folder on sort --apply;
-- 'keep' — the kept frame of the group. Trash (send2trash) deletes the files rows immediately.
CREATE TABLE IF NOT EXISTS dedup_choice (
    file_id INTEGER PRIMARY KEY REFERENCES files(id),
    action TEXT NOT NULL,                 -- keep | to_delete
    updated_at TEXT NOT NULL
);

-- v12 (F77): manual corrections made in the web app, which outrank every automatic
-- rule — the user looked at the frame, the classifier did not. One row per file: it
-- is either excluded from the layout or reassigned, never both. Wiped by
-- `reset_index` like every other manual decision (face labels, event names, dedup
-- choices): a from-scratch reindex starts from a clean slate.
CREATE TABLE IF NOT EXISTS manual_overrides (
    file_id INTEGER PRIMARY KEY REFERENCES files(id),
    action TEXT NOT NULL,                 -- exclude | reassign
    -- reassign: destination folder relative to the sort root, POSIX separators.
    -- NULL for exclude. Comes from outside, so the sorter must validate it before
    -- building a path from it.
    target TEXT,
    updated_at TEXT NOT NULL
);

-- v14 (F85c): a place the USER assigned, to a whole event or a whole source folder at
-- once. It cannot live in `places`: that table has exactly one writer (`geo`) and every
-- geo run recomputes it from scratch, so a manual place written there would survive
-- until the next run and no longer. Here it survives every recompute and is applied
-- where the layout is decided — the sorter prefers this row over `places` and reports
-- the file as confidence='manual', so a place the user chose is never mistaken for one
-- the program inferred.
--
-- The whole place comes from ONE source (the same rule F86 follows for the online/
-- offline mix): a manual row replaces country + city together, district included, and
-- never has a Nominatim country glued onto a hand-picked city. A country-only
-- assignment leaves city/city_geonameid NULL and lands in the `country_only` branch.
--
-- v28 (F202): `region_geonameid` — the admin1 region the user named instead of a city.
-- People remember a region («Карелия», «Тоскана») where the base only knows cities and
-- countries, and 7 492 frames of the live collection have no city at all while their
-- region is exactly what their owner does remember. The region is stored as a GeoNames
-- id and nothing else: admin1.tsv carries its own geonameid, so the name is localized by
-- the same names.tsv lookup a city gets, in all three languages.
--
-- One level per row, by the same rule: a region assignment leaves city/city_geonameid
-- NULL (and lands in the `region_only` branch), a city assignment leaves this NULL. An
-- older row, written before this column existed, simply has it NULL and keeps behaving
-- exactly as it did.
CREATE TABLE IF NOT EXISTS manual_places (
    file_id INTEGER PRIMARY KEY REFERENCES files(id),
    country TEXT NOT NULL,                -- ISO cc; always known (a city implies its country)
    city TEXT,                            -- canonical en/asciiname anchor, NULL = country only
    city_geonameid INTEGER,               -- GeoNames id of the city, NULL = country only
    region_geonameid INTEGER,             -- GeoNames id of the admin1 region, NULL = not a region
    updated_at TEXT NOT NULL
);

-- v17 (F124): the user's verdict on ONE frame's animal mark, which outranks the model's.
-- The pet threshold is 92% right, so out of 805 marked frames of the live collection some
-- 64 are not animals; the person who sees them in the "Animals" tab is the one who takes
-- the mark off, and it needs somewhere to live.
--
-- It cannot live in `frame_quality`: that table has exactly one writer (`junk`) and every
-- run recomputes it from scratch — after F120 the prompt fingerprint invalidates the rows
-- outright — so a manual mark written there would last until the next run and no longer.
-- The same reasoning, and the same shape, as `manual_places` (F85c) against `places`.
--
-- It is also NOT an action of `manual_overrides`: that column is about the LAYOUT
-- (exclude | reassign), and folding "this is not a cat" into it is how a file ends up
-- dropped from the layout because of what is in the frame.
--
-- The mark is applied WHEN READ, never when written: `junk` keeps computing
-- `frame_quality.pet` exactly as before, and the consumers (the album slice in
-- sorter.py, the tab in ui.py) prefer this row over it — one rule, `sorter.ANIMAL_IDS_SQL`.
-- That is what makes the edit survive any recompute at all, including a change of model,
-- of prompts or of the threshold: it does not live in what gets recomputed.
--
-- Two-way on purpose: a person takes a false mark OFF and puts a missing one ON. The
-- second direction is not hypothetical — it is how a frame the threshold missed gets into
-- the album at all. Wiped by `reset_index` with every other manual decision (face labels,
-- event names, dedup choices): a from-scratch reindex starts from a clean slate.
CREATE TABLE IF NOT EXISTS manual_pet (
    file_id INTEGER PRIMARY KEY REFERENCES files(id),
    is_animal INTEGER NOT NULL,           -- 1 = an animal (put the mark back), 0 = not one
    updated_at TEXT NOT NULL
);

-- Phase 2/5 (owner: F5-sorter): move journal for undo
CREATE TABLE IF NOT EXISTS move_batches (
    id INTEGER PRIMARY KEY,
    mode TEXT NOT NULL,                   -- city | person | event
    dest_root TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    operation TEXT NOT NULL DEFAULT 'move'  -- v8 (C16): move | copy — undo distinguishes them
);
CREATE TABLE IF NOT EXISTS moves (
    id INTEGER PRIMARY KEY,
    batch_id INTEGER NOT NULL REFERENCES move_batches(id),
    file_id INTEGER NOT NULL REFERENCES files(id),
    src TEXT NOT NULL,
    dst TEXT NOT NULL,
    hash TEXT NOT NULL,
    status TEXT NOT NULL                  -- planned | done | undone | failed
);

-- v13 (owner: F93-geo-cache): answers of the ONLINE geo provider, kept ACROSS runs.
-- geo recomputes places from scratch every time (session inheritance needs it), and
-- the in-memory cache died with the process — so adding 200 photos cost the same ~35
-- minutes of Nominatim as a full run. This table is the network, not the decision:
-- it caches what the provider said, never where a file ends up.
--
-- `key` is built by the code, not by SQL, because it has two shapes and SQLite would
-- treat NULLs in a composite PK as distinct rows:
--   "c:<city_geonameid>/<district_geonameid>"  — the normal key. The local base
--       already partitions coordinates by MEANING, which beats any grid: measured on
--       a 14 254-file collection, 603 requests against 6 219 for a 110 m grid, and
--       zero localities mixed against 0.9%.
--   "g:<lat>/<lon>"  — the fallback for coordinates the local base cannot resolve,
--       rounded to 3 digits (~110 m).
--
-- All three interface languages are stored side by side: language is a property of
-- the DATA, not of the run. Switching folder language must not cost a network pass,
-- and it used to leave the cities in the old language until the next full geo.
CREATE TABLE IF NOT EXISTS geo_cache (
    provider TEXT NOT NULL,               -- only 'online' writes here; offline never does
    key TEXT NOT NULL,                    -- see the two shapes above
    country TEXT,                         -- ISO cc — the same in every language
    country_name_ru TEXT, country_name_en TEXT, country_name_ja TEXT,
    city_ru TEXT, city_en TEXT, city_ja TEXT,
    district_ru TEXT, district_en TEXT, district_ja TEXT,
    updated_at TEXT NOT NULL,             -- for the staleness policy (borders do move)
    PRIMARY KEY (provider, key)
);

-- v30: producer-owned exchange lineage survives reset; freshness belongs to the index.
CREATE TABLE IF NOT EXISTS exchange_index_identity (id INTEGER PRIMARY KEY CHECK(id=1), generation TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS exchange_row_tokens (file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE ON UPDATE CASCADE, incarnation TEXT NOT NULL, version INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS exchange_collections (collection_id TEXT PRIMARY KEY, title TEXT NOT NULL, next_revision INTEGER NOT NULL DEFAULT 1, last_revision INTEGER NOT NULL DEFAULT 0, profile TEXT NOT NULL DEFAULT 'references' CHECK(profile IN ('references','previews')));
CREATE TABLE IF NOT EXISTS exchange_exports (snapshot_id TEXT PRIMARY KEY, collection_id TEXT NOT NULL, revision INTEGER NOT NULL, output TEXT NOT NULL, temporary TEXT NOT NULL, state TEXT NOT NULL, manifest_sha256 TEXT, package_sha256 TEXT, created_at TEXT NOT NULL, UNIQUE(collection_id,revision));
INSERT OR IGNORE INTO exchange_index_identity VALUES(1,(lower(hex(randomblob(4))) || '-' || lower(hex(randomblob(2))) || '-' || lower(hex(randomblob(2))) || '-' || lower(hex(randomblob(2))) || '-' || lower(hex(randomblob(6)))));
CREATE TRIGGER IF NOT EXISTS exchange_files_insert AFTER INSERT ON files BEGIN INSERT OR REPLACE INTO exchange_row_tokens VALUES(NEW.id,(lower(hex(randomblob(4))) || '-' || lower(hex(randomblob(2))) || '-' || lower(hex(randomblob(2))) || '-' || lower(hex(randomblob(2))) || '-' || lower(hex(randomblob(6)))),1); END;
CREATE TRIGGER IF NOT EXISTS exchange_files_update AFTER UPDATE ON files BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id=NEW.id; END;
CREATE TRIGGER IF NOT EXISTS exchange_files_delete AFTER DELETE ON files BEGIN DELETE FROM exchange_row_tokens WHERE file_id=OLD.id; END;
CREATE TRIGGER IF NOT EXISTS exchange_places_insert AFTER INSERT ON places BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_places_update AFTER UPDATE ON places BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id,NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_places_delete AFTER DELETE ON places BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_manual_places_insert AFTER INSERT ON manual_places BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_manual_places_update AFTER UPDATE ON manual_places BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id,NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_manual_places_delete AFTER DELETE ON manual_places BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_manual_overrides_insert AFTER INSERT ON manual_overrides BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_manual_overrides_update AFTER UPDATE ON manual_overrides BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id,NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_manual_overrides_delete AFTER DELETE ON manual_overrides BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_restored_files_insert AFTER INSERT ON restored_files BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_restored_files_update AFTER UPDATE ON restored_files BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id,NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_restored_files_delete AFTER DELETE ON restored_files BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_media_class_insert AFTER INSERT ON media_class BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_media_class_update AFTER UPDATE ON media_class BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id,NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_media_class_delete AFTER DELETE ON media_class BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_frame_quality_insert AFTER INSERT ON frame_quality BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_frame_quality_update AFTER UPDATE ON frame_quality BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id,NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_frame_quality_delete AFTER DELETE ON frame_quality BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_manual_pet_insert AFTER INSERT ON manual_pet BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_manual_pet_update AFTER UPDATE ON manual_pet BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id,NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_manual_pet_delete AFTER DELETE ON manual_pet BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_event_files_insert AFTER INSERT ON event_files BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_event_files_update AFTER UPDATE ON event_files BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id,NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_event_files_delete AFTER DELETE ON event_files BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_faces_insert AFTER INSERT ON faces BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_faces_update AFTER UPDATE ON faces BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id,NEW.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_faces_delete AFTER DELETE ON faces BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (OLD.file_id); END;
CREATE TRIGGER IF NOT EXISTS exchange_clusters_insert AFTER INSERT ON face_clusters BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (WITH RECURSIVE affected(id) AS (SELECT NEW.id UNION SELECT c.id FROM face_clusters c JOIN affected a ON c.merged_into=a.id) SELECT f.file_id FROM faces f JOIN affected a ON f.cluster_id=a.id); END;
CREATE TRIGGER IF NOT EXISTS exchange_events_insert AFTER INSERT ON events BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (SELECT file_id FROM event_files WHERE event_id IN (NEW.id)); END;
CREATE TRIGGER IF NOT EXISTS exchange_clusters_update AFTER UPDATE ON face_clusters BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (WITH RECURSIVE affected(id) AS (SELECT OLD.id UNION SELECT NEW.id UNION SELECT c.id FROM face_clusters c JOIN affected a ON c.merged_into=a.id) SELECT f.file_id FROM faces f JOIN affected a ON f.cluster_id=a.id); END;
CREATE TRIGGER IF NOT EXISTS exchange_events_update AFTER UPDATE ON events BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (SELECT file_id FROM event_files WHERE event_id IN (OLD.id,NEW.id)); END;
CREATE TRIGGER IF NOT EXISTS exchange_clusters_delete AFTER DELETE ON face_clusters BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (WITH RECURSIVE affected(id) AS (SELECT OLD.id UNION SELECT c.id FROM face_clusters c JOIN affected a ON c.merged_into=a.id) SELECT f.file_id FROM faces f JOIN affected a ON f.cluster_id=a.id); END;
CREATE TRIGGER IF NOT EXISTS exchange_events_delete AFTER DELETE ON events BEGIN UPDATE exchange_row_tokens SET version=version+1 WHERE file_id IN (SELECT file_id FROM event_files WHERE event_id IN (OLD.id)); END;
CREATE INDEX IF NOT EXISTS exchange_cluster_parent ON face_clusters(merged_into);

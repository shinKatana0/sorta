# Sorta–GeoStack exchange 1.0

Status: B1 implementation contract. MUST/MUST NOT are requirements for future B2/B3 implementations. Test helpers here are not production APIs. ZIP filename extension is `.zip`; no global file association is required. The format identifier is `sorta-geostack-exchange`.

## 1. Encoding and version rules

JSON is UTF-8 without BOM, duplicate object keys, nonfinite numbers or unpaired UTF-16 surrogates. Protocol strings contain Unicode scalars, no C0 control characters, and at most 4096 scalars; schemas impose smaller field limits. JSON object order is irrelevant to values. Integer fields use integer tokens (no fraction/exponent), within 0..9007199254740991 unless a schema narrows them. Booleans are not integers. Coordinates/confidence may be finite JSON numbers.

All schema properties are required unless explicitly stated otherwise. An explicit `null` means unknown/unavailable/not asserted as described below; omission is invalid. An empty assertion array means no exported assertion, **not** a negative analysis result. Do not convert unknown/null into zero, false, empty text, UTC or the Unix epoch. Optional `entities.json` may be absent only when no entity is referenced. A media `preview: null` asserts no supplied preview, not a decode failure verdict.

Schema version is `{ "major": 1, "minor": 0 }`. Different major: `E_VERSION`, without activation. A 1.x reader accepts a higher minor **only with the unchanged core schema** and supported required capabilities. Additive minor data belongs in namespaced `extensions` objects and optional capabilities. Unknown core fields remain invalid. A structural/core meaning change needs a new major; a minor version cannot silently weaken required meanings or introduce arbitrary archive members.

`required_capabilities` and `optional_capabilities` are disjoint unique arrays of case-sensitive ASCII identifiers. Unknown required capability: `E_CAPABILITY`. Unknown optional capability: ignore its meaning, keep its bounded extension data intact in stored snapshot metadata. Capabilities never excuse missing mandatory data/integrity checks. The only v1-defined capability is `previews`; when used it is required, not optional. Initial B3 may support no capabilities and explicitly reject preview packages. B1 format checkers support `previews` to validate the reserved profile.

`schema/*.schema.json` are JSON Schema Draft 2020-12 documents. Schema conformance is necessary, not sufficient: semantic, archive, integrity, selection, update and runtime rules are separate. B1's narrow offline schema evaluator supports only keywords present in these checked-in schemas and checks their definitions. It is not a general Draft 2020-12 implementation or an application validation dependency.

## 2. Archive and integrity

Required members: exactly one `manifest.json` and `media.jsonl`. Optional: one `entities.json`, and files `previews/<ASCII-id>.png` or `.jpg`. No originals, databases, embeddings, model weights, unrelated catalogue metadata, directory entries or other members. No executable entries, symlinks or other special file types. Only ZIP STORE/DEFLATE, regular files, no encryption, ZIP64 or split volumes. ZIP contents need not be extracted to validate them.

Member names are case-sensitive ASCII, `/` separator only, at most 128 characters. Reject absolute/drive/UNC paths, backslashes, empty/dot/dot-dot components and names outside the allowed grammar. Reject duplicate names and case-insensitive collisions before reading payloads. Reject incompatible central/local header metadata, truncated/corrupt compressed streams/CRC or unsupported ZIP methods. An original locator is never an extraction target. Do not follow a package's original locators during structural validation.

`limits.json` is normative:

| Bound | Limit |
|---|---:|
| ZIP bytes | 64 MiB |
| Total uncompressed payload, including manifest | 128 MiB |
| Single member | 32 MiB |
| manifest.json | 1 MiB |
| entities.json | 8 MiB |
| JSONL line, excluding LF | 64 KiB |
| Media records | 1..10,000 |
| Archive members | 10,003 |
| Combined people + events | 20,000 |
| Preview edge | 1..2048 pixels |
| Uncompressed/compressed ratio | <=200, compressed zero treated as 1 |
| JSON nesting depth | <=32, root depth 0 |

Check ZIP declared bounds before allocation, then enforce actual streamed bounds while reading. Check inventory-declared bounds as well. Nested schema arrays/strings have additional limits. Size/ratio/JSON-depth/length violations return `E_LIMIT`; validators must not allocate declared huge buffers to discover them.

`media.jsonl` contains one nonblank JSON object per line, LF only, a final LF, no CR. Its line count equals `manifest.record_count`. Record ordering is producer-chosen and immutable within a snapshot; it does not define membership identity.

Manifest fields are fixed by `manifest.schema.json`: `format`, `version`, `collection_id`, `snapshot_id`, `revision`, `display_name`, `producer {name,version}`, `created_at`, `profile`, capability arrays, `record_count`, `inventory`, `extensions`. `created_at` is a real Gregorian UTC instant `YYYY-MM-DDTHH:MM:SSZ` (known export time, not capture time).

The sorted, unique `inventory` lists **every member except manifest.json**, exactly once, with `path`, uncompressed `bytes` and lowercase hexadecimal `sha256` of its actual bytes. Sorting is ordinal ASCII by path. No inventory entry for manifest itself or the complete ZIP. The local consumer's **content_id** is SHA-256 of the exact UTF-8 manifest bytes after successful validation. It is not stored inside manifest. Because manifest binds every other member digest/length, content_id binds the full snapshot payload and header. Repacking compression/timestamps without changing member bytes preserves content_id; reformatting manifest JSON changes it and is incompatible with reuse of snapshot_id. No canonical JSON algorithm or self-referential ZIP hash is required.

`SHA256SUMS.json` outside packages pins every file of this B1 bundle except itself. It is transport/test provenance, not a photo collection signature. Integrity digests are not authentication; consumers must still treat all inputs as untrusted.

## 3. Identity and typed references

UUIDs are lowercase canonical `8-4-4-4-12` strings. Producer chooses stable random UUIDs for explicitly created collections and new UUIDs for immutable snapshots. Revisions are positive integers, strictly increase on each new committed snapshot of that collection; gaps allowed. Re-export/recovery of one snapshot reuses its exact payload bytes. Copying a producer database can fork lineage: use a single writer per collection or explicitly create another collection. Equal display names never merge collections.

`record_id`, `person_id`, `event_id` are case-sensitive opaque ASCII identifiers `[A-Za-z0-9_-]{1,64}` scoped to a snapshot. They are not paths. People and events have no global identity in v1. The same logical photograph may have different record IDs next revision. Full membership replacement is authoritative; do not infer cross-revision matching from row ID, filename, locator, hash or similarity.

Typed consumer references (conceptual tagged unions; no app classes implemented here):

```text
LocalLibraryItem { kind: local, local_catalogue_id, local_path_key }
ImportedItem { kind: imported, collection_id, snapshot_id, record_id }
OriginalLocator = WindowsPath { type: windows_path, value }
                | AndroidContentUri { type: android_content_uri, value }
PackagePreview { type: package_preview, path }
```

Existing local path identity may stay inside the standalone catalogue. An imported ID MUST NOT be stored in a Path field. Display name is independent of all locators. Windows paths must be absolute drive-letter paths with backslash separators, no device namespace/UNC/relative/traversal components, alternate data streams, wildcards, reserved device components or components ending with dot/space. Android URIs must be `content://` locators; a desktop cannot infer a path from one, and an imported URI transfers no grant. Package preview paths are relative to owned package storage, never the original filesystem. Unknown platform locator: browse metadata/owned preview; do not reinterpret it as another type.

`producer_ref { index_generation, row_id }` is optional scoped provenance; row_id is text, not a cross-platform integer identity. It is deliberately distinct from the selection token. SHA-256 + original byte length is exact-byte evidence, not logical record identity. Two explicitly selected files with identical bytes remain two records, even if their locators are equal. Preview identity uses the imported item plus preview path/digest; it is never inferred from the original digest.

## 4. Media, time and provenance

Every media line has the fields in `media.schema.json`:

| Field | Meaning |
|---|---|
| record_id, kind, display_name | Snapshot identity; photo/raw/video; user-facing filename/title only. |
| producer_ref | Null or index-generation/row provenance. No live DB dependency. |
| original | Typed locator/null, availability, indexed_bytes/null, native_digest/null, content/null. |
| capture | Nullable local date/time, precision, nullable offset, source/confidence. |
| original_gps | Null or point + `evidence: current_file_metadata`. Only coordinates physically observed in this selected file's metadata. |
| inferred_places | Named place assertions with session/trip/path/visual method and confidence; never original GPS. |
| manual_place | Null or human place assertion + nullable assignment instant. |
| layout_decision | Null or human exclude/reassign decision; target is opaque text, not navigation or filesystem authorization. Exclude requires null target; reassign requires nonnull target. |
| derived | Null or source producer_ref, operation, inherited_fields and inherited_gps. Parent may be unselected, never adds membership. |
| people, events | Referenced snapshot entity IDs; unique per record. |
| classifications | Exported label/source/confidence assertions; [] means absent analysis, not “no people”, “safe”, “not personal” or a negative score. |
| preview | Null or typed relative locator, distinct SHA-256/bytes, MIME type, pixel dimensions, upright orientation. |
| extensions | Bounded namespaced optional data; no embeddings/weights/unrelated catalogue records. |

`original.availability` is the producer's observation at export (`available`, `unavailable`, `unknown`), not a promise about the consumer. `native_digest` preserves Sorta's algorithm (`blake3` or `sha256`), value and `evidence: indexed`. A pHash is not accepted as a content digest. Never relabel BLAKE3 as SHA-256. `indexed_bytes` is cached evidence, not guaranteed current size.

`original.content` is null or SHA-256 + byte length + evidence (`fresh` or `cached`) + `verified_at` (UTC time the digest was actually measured, not time it was copied from DB). Fresh requires availability available and a locator. A future exporter must hash accessible selected originals freshly; previously verified SHA-256 may be retained as cached for unavailable originals. Native-only or no digest is valid for an unavailable record but cannot establish original-content verification. Missing originals are not removed from exported membership.

Capture object: `value` is null, `YYYY-MM-DD`, or `YYYY-MM-DDTHH:MM:SS`, valid Gregorian calendar. `precision` is unknown/date/second; `utc_offset_minutes` is null or -840..840. Null value requires unknown precision/source/confidence and null offset. Date precision has null offset. Nonnull value requires matching date/second precision and non-unknown source. Source is exif/filename/mtime/manual/unknown; confidence high/medium/low/unknown. Preserve producer's stored source/uncertainty; never infer zone from GPS, OS locale, mtime epoch or append Z to local capture text. Event started/ended use this same time representation, preserving known source or unknown bounds without inventing offsets.

Places carry nullable country_code/region/city/geonames_id, not implied coordinates. Manual and inferred assertions can coexist and disagree; preserve both. Empty place assertions carry no meaning and must not be invented. The first Windows map uses valid original GPS only. No-GPS with city/manual/derived coordinates stays in no-GPS filtering unless a later explicit map mode presents an approximate/source location with its provenance.

Derived metadata must not masquerade as metadata physically present in the derivative. `inherited_fields` names each inherited capture/gps/people/events/classification field once, with source producer_ref. Inherited GPS goes in derived.inherited_gps, requires a gps inherited_fields entry, and requires original_gps null. If current-file GPS was independently read, represent that as original_gps rather than declaring that GPS field inherited. Source links outside selection remain provenance, not broken media references. Capture copied from a source retains its original capture source plus the inherited_fields marker. Do not assume restored files already have all their parent's downstream people/events/classifications.

entities.json has people `{person_id,name}` and events `{event_id,name,origin,name_is_manual,started,ended}` arrays. Resolve Sorta merged clusters to effective labels before serialization. Export all event memberships, not layout's earliest-event shortcut. IDs unique within each entity kind; every reference resolves and every entity is referenced by selected media. No unrelated entity members, face vectors or global person system. Classification confidence null means unknown, not zero.

## 5. Preview profile reservation

`profile: references`: every preview null, no previews members/capability. Originals remain external; no decode required merely to export metadata.

`profile: previews`: at least one preview, required capability previews, other records may have null preview with a UI placeholder. Each preview has its own unique member path, inventory entry and matching checksum/length. No unreferenced/shared-path preview assets in v1. MIME/extension must agree. Pixels are upright exactly once; dimensions <=2048 match the actual image. Decode consumers must check actual dimensions/format before allocation, not trust JSON dimensions. B1's two-pixel PNG proves wire coherence, not production image decoder or Android readiness. Later producer uses existing decoding/orientation facilities, no new ML.

Consumer copies validated package previews into owned storage before activation; the ZIP or laptop must not be needed afterwards. External Android content grants are not portable storage. Maps remain separately installed offline GeoStack packages, not members of this photo ZIP.

## 6. Producer freshness precondition (B2)

Portable record identity and producer selection freshness are separate. The **producer-only token** is `{index_generation: UUID, row_incarnation: UUID, row_version: positive integer}`; see selection-token.schema.json and selection-cases.json. It is not serialized as record identity or into the ZIP. It is not a password, signature, photo checksum or global asset ID.

Generation rotates on reset/replacement of index lineage. Row incarnation is fresh on insertion/reinsertion, even if row ID/path/bytes are reused. Version increases when any export-relevant row/associated metadata or locator changes. Metadata fingerprints may implement invalidation internally, but must satisfy these token semantics; a row ID or mtime alone is insufficient. Tokens are captured with displayed rows from one coherent read and checked against the selected set before export. Index recreation, pruning/reuse, relocation, person/event/manual/classification edits must invalidate affected selections. Eligibility is rechecked live even if tokens match.

Selection request contains a nonempty explicit set of row IDs and their tokens. Missing/empty/duplicate IDs: REFUSE_SELECTION. No coherent metadata read snapshot: REFUSE_READ_SNAPSHOT. Missing row/token mismatch: REFUSE_STALE. Any prohibited selected item: REFUSE_FORBIDDEN. These are whole-export refusals; no skipped item, canonical counterpart or partial ZIP. Otherwise READY captures exactly those rows and their associations in one read snapshot. Ranked query changes do not change selected IDs; no ranking/model/plan_album call may reconstruct selection. People merge checkboxes and bounded person/event sample lists are not photo selections.

After capture, release long read locks; hash only selected originals, check they still match indexed identity where available, detect changed-during-read content. Serialize exports per collection; recheck generation/export cancellation before publish. A reset or mutation during staging cannot publish a silently substituted selection. Export lineage/revision survives index reset. Persist pending snapshot/reserved revision, validate closed staging ZIP, atomically publish output, finalize/recover producer history. Revision gaps acceptable; a crash cannot assign same revision to different content. B1 vectors test freshness decisions, not endpoints, migrations or persistence.

## 7. Consumer decisions and runtime boundaries (B3)

Always validate full package/integrity before update decisions, even for an apparent repeat. Maintain active heads by collection UUID and a compact ledger binding every accepted snapshot UUID to collection/revision/content_id, including historical/replaced snapshots. A UUID collision in any known collection/history must not bypass checks. Sequence vectors explicitly identify initial heads and optional seen_snapshots ledger.

Decision order:

1. Known snapshot UUID with incompatible collection/revision/content_id: REJECT_SNAPSHOT_CONFLICT.
2. No active head for collection: ACCEPT_NEW (display name irrelevant).
3. Lower revision than active head: REJECT_OLDER (even a historically accepted snapshot).
4. Same active snapshot/revision/content_id: NOOP.
5. Equal revision, different snapshot: REJECT_REVISION_CONFLICT.
6. Higher revision/new snapshot: ACCEPT_REPLACE.

ACCEPT_REPLACE replaces **only that collection's** membership. Do not union old IDs, upsert by physical path, merge equal content or remap by producer row ID. Clear/reconcile source-scoped selection/history and cancel old preview/place publications. A separate collection with the same title/content is separate. Removing one collection removes only its head/records/owned previews; other collection records, originals and local exclusions remain. Retain compact snapshot bindings for collision detection; removing all imported state explicitly is a separate user operation.

Original resolution is separate from format validity. Typed locator unavailable or absent: UNAVAILABLE. No exported SHA-256: UNVERIFIABLE. Compare actual bytes/SHA-256+length: VERIFIED or CONTENT_MISMATCH. Cached digest can be verified against current bytes but is not itself fresh proof. Never substitute another archive item or decode a replaced original as if it were the exported photograph. Reverify on renewed original access, including same-size/same-mtime replacements, and bind preview cache keys to typed item/snapshot/verified content. Verify/read from a stable handle or detect races; stat-only caching is insufficient. Snapshot metadata never mutates to follow replacement bytes.

Imported sources initially browse-only; block copy/move/delete-original/local exclusion mutation at command/service boundaries. Standalone library/index/exclusions remain independent and default. No shared DB, server, embedding transfer or new inference.

Stage into owned storage, validate before transaction, honor cancel before activation, commit active head atomically, publish UI after commit. Crash/failure/cancel preserves previous usable state; post-commit cleanup waits for readers and deletes only owned staging/snapshot assets. Producer filesystem publication and consumer persistence need recovery tests. **Schemas and B1 pure decision tests do not prove runtime atomicity**, correct UI routing, end-to-end Windows behavior or physical Android acceptance.

## 8. Validation results/errors

Success is VALID at format layer; update and selection outcomes are independent enums above. Machine error object is `{"status":"INVALID","code":"E_...","location":"member or field"}`; it must not silently accept a partial package. No locale-dependent error code or sensitive content echo required. A validator may include human text separately.

| Code | Meaning |
|---|---|
| E_ZIP | Malformed/unsupported archive/stream/CRC/special file. |
| E_ARCHIVE_PATH | Unsafe member path. |
| E_ARCHIVE_DUPLICATE | Repeated/colliding member name. |
| E_LIMIT | Bounded resource violation. |
| E_JSON | Encoding/JSON/duplicate keys/JSONL framing violation. |
| E_VERSION | Unsupported major. |
| E_SCHEMA | Wrong/missing field/type/range/core schema. |
| E_CAPABILITY | Unsupported required, repeated/overlapping capability or profile inconsistency. |
| E_INVENTORY | Missing/extra/unsorted/repeated inventory member. |
| E_INTEGRITY | Member length/digest mismatch. |
| E_COUNT | Media line count differs from declaration. |
| E_IDENTITY | Duplicate record/entity ID. |
| E_REFERENCE | Broken/unrelated entity/preview references. |
| E_LOCATOR | Invalid locator semantics. |
| E_METADATA | Inconsistent date/evidence/layout/preview metadata. |
| E_PROVENANCE | Contradictory inherited/current-file metadata. |

For fixtures with multiple defects the test helper uses archive path/duplicate/bounds checks, required members, manifest JSON/major/schema/capabilities, inventory/integrity, media framing/count/schema/IDs, entities and semantic references in that order. Production implementations may report any applicable error when defects overlap; each single-purpose corpus case must meet its expected code. E_EXPECTED is a test-harness assertion failure only, never a package protocol code.

## 9. Interoperability and scope

Use ordinal string IDs and lowercase hash hex; parse protocol integers into .NET Int64/Kotlin Long/Python int, not Int32/floating point. JavaScript stays within the safe-integer bound. UUIDs are strings on wire; Guid/UUID conversion must preserve canonical text. Offset null is nullable Int/Long, not UTC default; local capture text is not parsed with default timezone. Coordinates are Double with explicit finite/range checks. JSON string length is Unicode scalar count, not UTF-16 code-unit count; .NET EnumerateRunes/Kotlin codePointCount avoids supplementary-character disagreement. Empty lists are no assertions, never computed negatives.

Run each repository's pinned bundle independently. The Python helper validates this corpus, supported schema subset, referential/semantic integrity, deterministic generation and pure decisions. The standalone .NET 10 probe independently reads valid wire values, checks actual SHA-256 inventories and the same decision vectors; it is not a full malicious-ZIP/schema validator. Neither touches production databases/locators. Kotlin implementation and device validation are later work in the existing Android project.

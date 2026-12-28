# Synthetic corpus expected outcomes

Format validity is independent of update and selection decisions.

| Package | Format result |
|---|---|
| `references.zip` | `VALID` |
| `native-blake3.zip` | `VALID` |
| `update.zip` | `VALID` |
| `conflict.zip` | `VALID` |
| `same-snapshot-changed.zip` | `VALID` |
| `same-snapshot-new-revision.zip` | `VALID` |
| `other-collection.zip` | `VALID` |
| `previews.zip` | `VALID` |
| `future-minor-optional.zip` | `VALID` |
| `unsupported-major.zip` | `E_VERSION` |
| `required-capability.zip` | `E_CAPABILITY` |
| `wrong-count.zip` | `E_COUNT` |
| `bad-checksum.zip` | `E_INTEGRITY` |
| `declared-oversize.zip` | `E_LIMIT` |
| `invalid-coordinate.zip` | `E_SCHEMA` |
| `broken-entity.zip` | `E_REFERENCE` |
| `duplicate-record.zip` | `E_IDENTITY` |
| `inherited-as-original.zip` | `E_PROVENANCE` |
| `unsafe-path.zip` | `E_ARCHIVE_PATH` |
| `absolute-path.zip` | `E_ARCHIVE_PATH` |
| `duplicate-member.zip` | `E_ARCHIVE_DUPLICATE` |
| `case-collision.zip` | `E_ARCHIVE_DUPLICATE` |
| `unlisted-member.zip` | `E_INVENTORY` |
| `manifest-oversize.zip` | `E_LIMIT` |
| `truncated.zip` | `E_ZIP` |

| Sequence | Initial head(s) | Incoming | Decision |
|---|---|---|---|
| first-import | empty | references.zip | ACCEPT_NEW |
| reimport | 1:30000000-0000-4000-8000-000000000001 | references.zip | NOOP |
| update | 1:30000000-0000-4000-8000-000000000001 | update.zip | ACCEPT_REPLACE |
| older | 2:30000000-0000-4000-8000-000000000002 | references.zip | REJECT_OLDER |
| conflict | 1:30000000-0000-4000-8000-000000000001 | conflict.zip | REJECT_REVISION_CONFLICT |
| snapshot-mutated | 1:30000000-0000-4000-8000-000000000001 | same-snapshot-changed.zip | REJECT_SNAPSHOT_CONFLICT |
| snapshot-reused | 1:30000000-0000-4000-8000-000000000001 | same-snapshot-new-revision.zip | REJECT_SNAPSHOT_CONFLICT |
| same-title-separate | 1:30000000-0000-4000-8000-000000000001 | other-collection.zip | ACCEPT_NEW |
| other-source-survives | 1:30000000-0000-4000-8000-000000000001,1:30000000-0000-4000-8000-000000000004 | update.zip | ACCEPT_REPLACE |
| historical-snapshot-reused | 2:30000000-0000-4000-8000-000000000002 | same-snapshot-new-revision.zip | REJECT_SNAPSHOT_CONFLICT |

Selection, original-resolution and removal vectors contain their explicit initial inputs and expected outcomes in the adjacent JSON files.

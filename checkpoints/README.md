# Checkpoints

Place the released files here (they are not tracked by git):

| File | SHA-256 |
| --- | --- |
| `stbooster_pretrain.pt` | `f44a3690db472d07cf706e603c38cdc9cab6e5cfe26284090f1f773419a28549` |
| `stbooster_r2rce_nav.pth` | `66b676cb376acf62be45febac9da21d28199f1b0171a565989b85d3dbacace2a` |
| `stbooster_r2rce_second_opinion.pth` | `db48d22d2ad6e9543c1f42ce744da99ba3af3657be2750f2f012896cd0d9197d` |

Verify with `sha256sum -c SHA256SUMS` from this directory. The files hold weights only;
see `docs/REPRODUCTION.md` for how each one was trained and selected.

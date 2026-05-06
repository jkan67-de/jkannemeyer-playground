# jkannemeyer.com playground

Swappable interactive concepts for the main site, tracked as their own
repo and consumed as a submodule under `playground/` so a study topic can
be developed and rotated independently of the site.

## Layout

```
index.ts                ← stable entry; re-exports the active concept
concepts/
  <concept>/            ← one folder per algorithm or study question
    index.ts            ← exports the concept's components
    ...
```

One concept active at a time. New topics become sibling folders under
`concepts/`, not edits inside an existing one.

## Swapping

- **Quick**: change the re-export in `./index.ts`.
- **Per-topic branch**: branch this repo per study topic; the main repo's
  submodule pin tracks whichever commit is checked out.

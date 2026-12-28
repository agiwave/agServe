# agServe Desktop (deferred)

Desktop frontend is intentionally deferred; the CLI (`apps/cli`) is the primary
frontend and drives `agserve_runtime`. This directory is reserved for the
desktop front end (Qt/ImGui or native shell) which will consume the same
`agserve::runtime::Engine` public API without bypassing the runtime module
boundary.

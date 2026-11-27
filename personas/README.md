# Personas

This directory contains public example personas and shared default
instructions. They are product examples/defaults, not private deployment
truth.

A fresh clone may use these files directly. A real deployment should copy or
create its persona and fleet roots outside the product checkout, then point
`persona.profile_root`, `persona.fleet_root`, and
`harness.skills.shared_root` at those deployment-owned locations.

When upgrading the product, diff upstream example/default changes against the
private copies and adopt them deliberately. Do not let live identity silently
track upstream behavioral edits.

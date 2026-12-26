# GitHub release setup

1. Create the repository under `subashram` and push the reviewed snapshot's `main`. Use the release snapshot as the source of that push.
2. In **Settings → Rulesets**, import [Protect default branch](rulesets/default-branch.json) and confirm enforcement is **Active**. It requires a pull request and blocks deleting or force-pushing the default branch. It matches the zero-review minimum used by the owner's other public repos.
3. Enable private vulnerability reporting, secret scanning with push protection, and Dependabot alerts in the repository security settings. Enable GitHub's [account-level block on pushes that expose a private commit email](https://docs.github.com/en/account-and-profile/how-tos/email-preferences/blocking-command-line-pushes-that-expose-your-personal-email-address).
4. Check that **Course source checks** succeeds on GitHub. The workflow checks tracked files, Python syntax, and generated diagrams. Run the [full test suite](../CONTRIBUTING.md) on Apple silicon for Metal and model changes.

Verify the active rules for `main` after import.

```bash
gh api repos/subashram/inference-speedrun/rules/branches/main --jq 'map(.type)'
```

Expect `deletion`, `non_fast_forward`, and `pull_request`. [GitHub ruleset import instructions](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/creating-rulesets-for-a-repository#importing-prebuilt-rulesets)

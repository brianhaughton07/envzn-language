# Contributing

Thank you for looking. Please read this before opening anything — the answer is unusual and
the reason matters.

## This repository is a derived view

Envzn is authored, built and tested in a single private tree, and promoted here as a unit. A
compiler change and the module that exercises it land in one commit and are gated by the
same test suites; splitting that across repositories would mean landing half a change and
hoping. The promote replaces this tree wholesale, so **a file edited here is overwritten the
next time it runs.**

## So: issues are open, pull requests are not

Issues on this repository are the one way in, for every Envzn repository. The domain
repositories, as they open, point here rather than keeping trackers of their own, so you never
have to guess which repository owns the problem.

Pull requests are switched off. One could not be merged into the tree it would have to reach,
and a patch merged here would silently disappear at the next promote, which is a worse outcome
than one politely declined. A fix still has a way in: see *Send a fix* below.

This is expected to change. When there is a path for an outside change to reach the private
tree — and when there is someone other than me to review it — the domain repositories will
take pull requests.

## Report a defect

This is genuinely valuable right now, especially anything found while building on a machine
that is not mine — a different macOS version, a different Linux, a different toolchain. Open
an issue here and include:

- what you ran, exactly;
- your platform: operating system and version, architecture, and compiler;
- your Envzn version, the `version` field of your build's `buildinfo.json`;
- the **exact** output, not a summary of it;
- what you expected instead.

**What happens next.** I open a linked issue in the private tree, where it is ranked alongside
everything else, and say so on yours. Your issue stays open until the fix reaches this
repository, and then I close it naming the sync that carries the fix, so you can pull and check
it yourself. If what you found is the language working as specified, I close it with the reason
and the part of the constitution that says so.

## Send a fix

Describe the change in the issue, or attach the patch. If you attach code, sign it off under
the [Developer Certificate of Origin](https://developercertificate.org): add the line

    Signed-off-by: Your Name <your@email>

to the patch. It certifies that you wrote the change, or otherwise have the right to submit it,
under the MIT licence these repositories carry. A signed-off patch can be applied as you wrote
it; without the sign-off I write the change myself from your description, so a fix you send is
a precise account of what is wrong as much as it is code. Either way it runs through the full
test suite in the private tree and reaches you in the next sync, with you credited as a
co-author and your sign-off carried with it.

The DCO covers `envzn-language`, `envzn-data-science`, `envzn-finance` and `envzn-rdbadapters`.
Any other Envzn repository says in its own README what it asks of a contribution.

## Tell me the language is wrong

Envzn is defined by a written specification — `Article I` of the constitution in
`docs/constitution.md` is normative and wins over the implementation on conflict. If a rule
there is incoherent, or contradicts another rule, or describes something the compiler does not
do, that is a defect in the specification and I want to know. Open an issue.

## Tell me something reads badly

The first of the six traits is *readable*, and the measure is deliberately demanding: a
developer who does not know Envzn should still be able to follow what a program does. If a
construct fails that, saying so in an issue is useful.

## What will not change

Some things are settled and are not open questions: there is no `null` and no optional type;
there is no cast; generics stay bounded and there will be no template metaprogramming; and
`SELF` is permanently absent. Each is argued in the constitution. Disagreement is welcome —
but as a discussion of the reasoning, not as a bug report.

Copyright © 2026 The Data Science Group, LLC.

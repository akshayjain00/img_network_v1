```text
What this is:      A plain-language critique of the img_network plan as of November 2026.
Who it's for:      Anyone deciding whether to keep spending time on it; no technical background assumed.
What to do with it: Read it before way-forward.md; it explains that file's recommendation.
Status:            reviewed
```

# Critique of the plan

Start at [status.html](status.html).

**The workshop is excellent, the measuring tools are excellent, and nobody has checked whether there is anything in the ground to dig up.**

## What the project is trying to do

Take a pile of phone photos and find surprising links between them. The dream link, called a *bridge*, is the same thing turning up in two unrelated moments: one mug, at home and on a trip years later. The end goal is a web of photos you can explore.

## What is solid

- **The original photo web works.** Every stage after tagging ran correctly in this review on the real 196 photos.
- **The first experiment is honest.** In June the owner rated 30 photo pairs without knowing which ones the program chose. The program's pairs won 14 to 10, and the write-up says plainly that this is too small to count. The sums check out.
- **The code is careful.** All 168 automatic checks pass. A step run twice gives the same answer, even five months apart.

## What is risky

- **A bridge is a matching word, not a matching object.** The program links two photos when the same label appears on both. It never compares the pictures, like a librarian shelving two books together because both titles contain "table".
- **On real photos the idea has found nothing yet.** Of 91 proposed bridges, one passed the program's own filter, and it joins three photos of one saree from a single morning to a different saree seven months later. The top-scoring bridges were stray characters read off screenshots: `1`, `-`, `:`.
- **The fix exists only on paper.** The same-object checker is a 190-line design with no code.
- **The inputs are missing.** The plan needs 500 to 1,000 photos and three outside raters; it has neither.
- **The final picture was never planned.** No document describes a 3D view. Today's view is flat.

## Where effort went versus where value is

About 3,900 lines of designs and plans sit beside about 5,200 lines of program. The five newest program files are a finish-line camera for a race with no runners: nothing feeds them, and they are not on the main copy of the project.

The value sits in one cheap question: do good bridges exist in a real photo collection? More photos and an hour of the owner's own eyes would answer it.

## What the review loops bought

Each design went through three or four rounds of critique: proofreading a recipe four times before tasting the dish.

They bought three things. Early flaws were caught: the first design's own count of findings fell from 57 to 3. The "too small to count" verdict came out of them. Several costly ideas died before any code was written.

They missed three things. No round asked anyone to look at real output, where the junk bridges show in a single run. Each round raised the bar (more raters, more photos, more statistics) for an experiment with no candidates. The last design was written after the program had already found zero real bridges: a second lock for a door with nothing behind it.

## Bottom line

Good engineering, pointed at the wrong next step. Stop designing, get more photos, and look at what comes out.

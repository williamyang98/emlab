# To Do

Work that is known about and deliberately left for later. There is one page for each area of the code, listed in
the sidebar.

## Keep changes inside one page

Adding, changing or finishing an item should usually touch only the page of its area:

- **Everything about an item is in its page**: what is wrong or missing, how to see it, where the code is, and when
  it is done. Don't repeat it, or its status, in this index, in other docs or in code comments.
- **An item has one page.** If it touches several areas, put it in the one where most of the work is.
- **New pages need no other change.** The sidebar lists every file in `web_app/docs/todo/`, by its heading.
- **Delete an item in the commit that finishes it.** Git keeps the history. What others need to know afterwards
  goes in the design page, the guide or a pitfall.

If a small change to the list means editing several files, the same fact is written down in more than one place. Such
scattered edits ("shotgun changes") are easy to leave half done, so move the fact into one page instead.

The same goes for the work itself: split an item so that each part can be done within one area of the code.

## What an item says

- **A bold title** with the problem or the missing feature.
- **How to see it**, for a bug: the shortest steps or input.
- **Where**: the file and function, without line numbers, which go stale.
- **Done when**: what someone can check.

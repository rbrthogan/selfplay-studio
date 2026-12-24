# Selfplay Studio · Film transcript

[Watch the film](https://rbrthogan.github.io/selfplay-studio/) · [English captions](film.en.vtt) · [MP4](selfplay-studio.mp4)

*Launch film · 1 minute 16 seconds · English text and instrumental music*

The film shows the scores recorded during those playtests. [Current Studio
results](bushnell_metrics_calculation.md) use Go 9×9 XL as 1.000.

## 00:00 · Can a game playtest itself?

Four wooden notes sound. Black and ivory counters click into an orange Four in a Row board. Player 1 completes a diagonal on move 25 of game 22. The winning cells are E4, D3, C2 and B1.

## 00:04 · Drop in a design

A file called **four-in-a-row.md** slides into Studio. Four in a Row has built-in rules. The designer selects **Start training**. A time-lapse shows one model playing both sides on the local GPU.

## 00:12 · The learner auto-scales

When progress stalls, a bigger model takes over. Four stacks build up from **Small** through **Medium** and **Large** to **XL**. Each plate represents a block of the neural network. More channels let the model look for more patterns at once. More blocks help it combine those patterns.

## 00:16 · Training loss

The stacks fold into a chart of training loss. The line falls, levels off and drops again as each new stage begins. Studio tests the model against earlier versions to decide when to scale up.

The two-hour run used for the replays reached **Medium** after about 80 minutes. Medium starts after update 204,527. Small had 305,370 adjustable parameters and Medium had 2,381,658. The run logged **132,145 training games** and **216,781 updates**.

## 00:20 · Watch it choose

Seven notes sound. Bars above the seven columns show the share of search visits for each possible move. Before move 8 of game 22, the search spent the most time on column C. A ring marks column F, which received **44 of 255 visits**. Studio samples early moves using the visit counts, so the most popular move doesn’t always get played.

## 00:24 · The Bushnell index

**Decision complexity.** How many choices stay open? **Tension.** How much is at stake? Two lines join at a single score.

In August 2026, Four in a Row scored **0.082** across 500 self-play games.

## 00:28 · Now test your design

The file **orrery.md** glides onto a drawing of a dial. The designer selects **Connect to ChatGPT**, then **Use plan and start**. A check mark appears.

## 00:36 · Orrery

Three navy rings fall into place around a gold compass rose. Twelve sockets circle each ring. The three sockets at the same hour form a spoke.

## 00:40 · Place a stone

The players take turns filling empty sockets. Each placement turns its ring one hour clockwise, carrying both players’ stones. The first stone lands on the inner ring at 7 o’clock and turns to 8 o’clock.

## 00:44 · One spoke wins

The outer ring clicks to a stop. In game 424, three stones line up at 5 o’clock. A bright line marks the winning spoke.

## 00:48 · Put it to the test

The board and training curve race forward. In two hours the player logged **78,081 training games**. Studio then evaluated 500 self-play games.

## 00:52 · Too one-sided

Each orange dot marks a win for Player 1. Every dot is orange. A warning appears under **100%**. The game is **too one-sided**. Player 2 won **0 of 500 games**. The Bushnell index was **0.004**.

## 00:58 · Change one rule

The designer crosses out **One spoke wins** and changes it to **Two spokes at once**. A second spoke lights up on the board.

## 01:02 · Test it again

Studio trains a fresh player for the same two hours and runs **500 more games**.

## 01:06 · A closer game

The new results show orange and ivory wins and a few draws. Player 1 won **270 of 500 games (54%)**. The Bushnell index rose from **0.004 to 0.206**.

## 01:12 · Selfplay Studio

Two orange dots settle into the logo. The last chord fades.

**Change one rule. See what happens.**

## About the recordings

The film uses an earlier Four in a Row run. The [classic game comparisons](studio.md#compare-games) in Studio use the December 2026 measurements.

The one-spoke and two-spoke games used separate players. The first two-spoke player had a model warning. See the [repeat playtests and limitations](studio-performance.md#what-changed-when-we-changed-one-rule) before drawing conclusions from the score.

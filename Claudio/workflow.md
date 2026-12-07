# Gesture workflow

Use the same persona ID, talk name and original video as the other components. Recording ID `F01_talk1` = persona `F01`, talk `talk1`.

## Once per speaker

1. Record (or reuse the team's) normal and scripted videos, camera fixed, upper body and hands in view.
2. Gesture app, **1. Normal style**, choose the normal video: finds the gestures and saves the speaker's usual
   style in `Claudio/data/personas/<persona>/normal.json` (gesture rate, size, arm use, beat-like and repeated
   share). Needs at least 5 gestures to be useful, so the speaker should talk with their hands as usual.
3. **2. Scripted video**: open the timeline and check that the "wave", "fast gestures with both hands" and
   "keep hands still" steps show up where they should. For a better check, mark the gestures of one minute by
   hand in a `marks.csv` and use **Check with marks**.

## Each talk

1. Gesture app, **3. Analyse talk**, choose the original video (same camera position as the normal one): gestures, windows, style and, if the normal style exists, the segments
   that differ from it (`gesture_review.csv`).
2. **Timeline** shows the picture; compare it with the video before trusting a result.

## Settings

All at the top of `gesture_style.py` and `review.py`. A gesture starts above 1 shoulder width/s and ends
after 250 ms below 0.5; it has to last 300 ms and move 0.25 shoulder widths. Beat-like = up to 800 ms and
0.6 shoulder widths. Review flags a 30 s segment when the gesture rate or size is 1.5x higher or lower than
normal, a share changes by 30 points, or the dominant arm changes. None of this is tuned on labelled data yet.

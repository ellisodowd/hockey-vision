# Hockey labeling guide

Thanks for helping! You'll draw boxes around everyone on the ice in frames from Cal hockey games and tag their team and jersey number. The labels train our player-detection model.

Everything runs in your browser. Nothing to install, and the game video never leaves your computer.

## Getting started

1. Use **Chrome** on a laptop or desktop.
2. Download the game video you were assigned (an .mp4 file) to your computer.
3. Open the labeling link you were sent. Enter your name when it asks. To change it later, click 👤 at the top right.
4. Click **＋ Games** and choose the video:
   - **Game name:** keep the suggested name unless you were given one.
   - **Frames:** 200, unless told otherwise.
   - **From / To:** if you know when the game starts and ends, enter those times to skip warmups.
   - Click **Add game** and leave the tab open. Taking frames and pre-boxing them takes a few minutes; the first run also downloads the detector (about 40 MB).

Your work is saved in this browser on this computer. Use the same browser each time, and don't clear its site data until you've sent your labels.

## For every frame

1. **Box every person on the ice**, including tiny far-side players and people who are partly hidden (draw where the full body would be).
   - Draw each box from helmet to skates. Leave out the stick.
   - Don't box the bench, fans or off-ice staff. A player climbing over the boards counts once their skates touch the ice.
2. Most frames come **pre-boxed by our model**. Fix the boxes that are wrong, add any it missed, and press <kbd>X</kbd> to delete the pre-boxes you didn't touch (usually the bench and fans).
3. For each box, set:
   - **Class:** player, goalie or referee.
   - **Team:** home (Cal), away, or none (referees).
   - **Number:** fill it in **only if you can actually read it in this frame**. Never fill in a number because you know who the player is. If you can't read it, leave it blank.
4. Press **Done** (<kbd>Enter</kbd>). The page only accepts it once every box has a team.

**▶ Clip** (<kbd>V</kbd>) plays a few seconds around the frame so you can see what's happening. After a page reload it asks you to choose the video again. Still, label only what's in the frame itself.

## Throw out frames that aren't game play

Press **Remove frame** (<kbd>R</kbd>) for anything that isn't live game play:
- intermissions, including the kids' games played between periods
- warmups
- an empty rink
- frames with the camera blocked

Press <kbd>R</kbd> again to undo.

## Sending your labels

Click **Send labels**, then **Download labels**. You get a small `.json` file; send it to Ellis.

You can send a file partway through and another one later. Each file includes everything so far, and only frames marked **Done** are used.

## Tips

- Scroll to zoom and drag to pan. Press <kbd>F</kbd> to fit the image back to the screen.
- All keyboard shortcuts are listed in the side panel. Press **?** for help.
- Your work saves automatically. You can close the tab and come back.
- Not sure about something? Leave the frame as todo and ask Ellis. Don't guess.

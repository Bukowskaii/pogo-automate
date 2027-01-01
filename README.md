# pogo_automate

*Sends your Pokémon GO gifts and keeps your GO Plus connected, on real Android phones, from a Windows PC.*

[![Ko-Fi](https://img.shields.io/badge/Ko--fi-F16061?style=for-the-badge&logo=ko-fi&logoColor=white)](https://ko-fi.com/bukowskaii)
[![License](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

It looks at the phone's screen over ADB (Android's debugging connection), works out which screen the game is on, and taps like a person would. Nothing is installed on the phone and the game isn't modified.

> **Automating Pokémon GO is against its terms of service, and accounts can be banned for it.** Nothing here promises to be undetectable. Use it at your own risk.

## What works

| Phone | Screen size | Status |
|---|---|---|
| Galaxy S25 Ultra | 1080x2340 | ✅ **Validated** in daily use |
| Galaxy S20 FE | 1080x2400 | ✅ **Validated** in daily use |
| Other phones, 16:9 to 22:9 | such as 720x1600, 1080x1920, 1440x3200 | ⚠️ **Experimental.** Has to pass an automatic check first. Those three were tested by changing the S20 FE's screen size, not on other phones |
| Tablets, unfolded foldables, landscape | | ❌ Never tapped. The game sizes its buttons differently there |

Only Windows, and only the game in English, has been used.

## What it does

- **Sends gifts.** Sorts the friends list by who can receive one, sends to each, and stops when the list shows everyone already has a gift. It never opens gifts you've received.
- **Watches the GO Plus.** Checks about once a minute, taps to reconnect it, and starts a gift run after each reconnect.
- **Steps aside for you.** If you open another app or tap in the game during a gift run, the run pauses, then carries on once the phone has been left alone for a minute.
- **Gets unstuck.** If the game sits on a leftover card or menu for three minutes with nobody touching the phone, it closes it and returns to the map.
- **Picks up new phones.** Plug one in over USB and it's added, put on wireless ADB and watched.
- **Checks new screen sizes.** Before using a phone with a new size, it walks from the map to a friend's card and back, checking every step. Nothing is sent or opened.
- **Knows which account it's on.** Reads the trainer name off the map, so accounts can move between phones. For a new name it asks you first; nothing is sent or saved until you confirm.
- **Scans your friends list.** Records hearts, lucky friends and waiting gifts over time. It only scrolls and never opens a friend.
- **Cleans out your item bag.** You say how many of an item to keep, from potions to TMs and evolution items, and it throws away the rest. Items without a number are never touched. It shows you a preview unless you ask for the real thing, and checks the item and amount on screen before each YES. The watchdog can do it every few days, if you switch that on. **Thrown-away items can't be recovered.**
- **Writes down your Pokédex.** It scrolls through the normal, shiny, lucky, XXL, XXS, shadow, purified or 100% Pokédex and saves which Pokémon are caught to a CSV file per type. Each one is compared with the counts the game shows, and isn't saved if they differ. It only looks. Mega, G-Max and costumes aren't covered. The results can go to a Google Sheet too.

## Setup

You need:

- Windows and [Python 3](https://www.python.org/downloads/) (developed on 3.14)
- [Android platform-tools](https://developer.android.com/tools/releases/platform-tools), with `adb` on your PATH
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki), installed in its default folder, `C:\Program Files\Tesseract-OCR`

1. Download this repo, then in its folder:

   ```bat
   py -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. On the phone, turn on **Developer options → USB debugging**, connect it to the same Wi-Fi as the PC, and open Pokémon GO.
3. Double-click `watchdog.bat`.
4. Plug the phone in over USB and accept **Allow USB debugging**. It's added to the list by itself.
5. If its screen size is new, leave Pokémon GO open on the map and don't touch the phone for a minute or two while it's checked. The result shows in the watchdog window.
6. When the account window opens, check the name against the picture and confirm it. You can unplug the phone now.

After a phone restarts, plug it in once while the watchdog is running to turn wireless back on.

## Everyday use

| Start | What it does |
|---|---|
| `watchdog.bat` | Watches every phone on the list |
| `send-gifts.bat` | Asks which phone, then does one gift run |
| `scan-friends.bat` | Asks which phone, then scans the friends list |

To change things, run these with `.venv\Scripts\python.exe`:

| Command | What it does |
|---|---|
| `-m tools.devices` | Lists phones and accounts |
| `-m tools.devices phone SERIAL --name "Pixel"` | Names a phone |
| `-m tools.devices phone SERIAL --watch off` | Leaves a phone alone |
| `-m tools.devices calibrate SERIAL` | Checks a phone's screen again, for example after a game update |
| `-m tools.devices account NAME --gifts off` | Turns automatic gift runs off for an account |
| `run.py gift-report` | Shows the friends skipped most often, per account (`--sort most`: who gets the most gifts) |
| `-m tools.items keep "Great Ball" 0` | Sets how many of an item to keep (`--account NAME`: only for that account) |
| `-m tools.items never "Fast TM" --account NAME` | Never touches an item on that account, even if there's a number for every account |
| `-m tools.items` | Lists those numbers |
| `run.py --serial SERIAL items` | Reads the item bag and shows what's over. Nothing is thrown away |
| `run.py --serial SERIAL items --throw-away` | Really throws it away (`--only "Great Ball"`: just that item) |
| `-m tools.items auto 3 --account NAME` | Lets the watchdog throw it away for that account, at most every 3 days, right after a gift run (`auto off`: never). It's off until you do this. If one fails, there are no more until you switch it on again or a cleanup by hand works |
| `run.py --serial SERIAL pokedex --type shiny` | Saves which Pokémon are caught to `data/pokedex` (without `--type`: normal, shiny and lucky). About 8 minutes per type |
| `-m tools.pokedex_sheet --account NAME` | Copies that account's saved Pokédex to your Google Sheet, one tab per type (see below) |

## Your data

**Everything stays on your PC unless you set up Google Sheets.** History is in `data/`, logs in `logs/` and screenshots in `screenshots/`; all three are ignored by git. They include your friends' trainer names and pictures of your map, so look before you share them.

To copy history to a Google Sheet, follow the notes at the top of `tools/sheets_webhook.gs` and put the address in `.env` (see `.env.example`). Treat that address like a password.

The same script keeps one tab per Pokédex type (`Pokedex Normal`, `Pokedex Shiny`, `Pokedex Lucky`, ...) up to date when you run `-m tools.pokedex_sheet`. Your other tabs can read from them, for example `=XLOOKUP(25, 'Pokedex Shiny'!A:A, 'Pokedex Shiny'!D:D)` for Pikachu. It never writes to a tab of yours, and one sheet holds one account: for another account, use a copy of the sheet.

Wireless ADB listens on port 5555 of the phone. A new PC still has to be approved on the phone, but only use it on a network you trust.

## Known gaps

- **Tablets don't work yet.** The friends list keeps its proportions there but the round buttons shrink, so no single scale fits.
- **A failed screen check needs a look.** The watchdog tries twice, then leaves the phone alone. The reason is in `-m tools.devices`, with a picture in `screenshots/`.
- **Game updates can move things.** Runs stop when a screen isn't what they expect; the log and a screenshot say where.
- **Some popups aren't handled.** "You're going too fast!" is left for you on purpose.
- **Name reading isn't perfect.** `0` and `O` look the same to it, so friends' names in the history can be slightly off.

## Development

```bat
.venv\Scripts\python.exe -m unittest discover -s tests
```

No phone is needed. A few tests compare against your own saved scans and skip without them. The test screenshots are real, with names, places and statistics replaced by made-up ones.

| File | Purpose |
|---|---|
| `tools/watchdog.py` | Runs one watchdog per phone and adds new ones |
| `tools/goplus_watchdog.py` | The watchdog for one phone |
| `flows/gifts.py` | Decides who to send to and when to stop |
| `flows/items.py` | Reads the item bag and throws away what's over your numbers |
| `flows/pokedex.py` | Scrolls through the Pokédex and saves what's caught |
| `src/gift_state_machine.py` | Moves between screens and checks where each tap landed |
| `src/cleanup_schedule.py` | Remembers when each account's bag is due |
| `src/popup_guard.py` | Decides when it's safe to close something |
| `src/autocalibrate.py` | Checks a new screen size before it's used |
| `src/accounts.py` | Works out which account is on a phone |
| `src/screens.py` | How each screen is recognised |

## AI Assistance

This project was built with the assistance of [Claude](https://claude.ai) (Anthropic). Feature direction, decisions and real-phone testing are driven by the project author; Claude handles much of the implementation and debugging.

## License

MIT, see [LICENSE](LICENSE). Not affiliated with or endorsed by the makers of Pokémon GO.

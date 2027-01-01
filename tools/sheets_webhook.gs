// Google Apps Script Web App that receives a JSON object of named
// fields from pogo_automate and appends them as one wide row to the
// "Friendship Logging" tab -- one row per event (a roster scan
// observation, or a gift-send outcome), with blank cells for whatever
// fields that event type doesn't populate. Deploy: Extensions > Apps
// Script (paste this, replacing any boilerplate) > Deploy > New
// deployment > type "Web app" > Execute as "Me" > Who has access
// "Anyone" > Deploy. Copy the resulting /exec URL into
// SHEETS_WEBHOOK_URL in the project's .env file (see .env.example).
//
// "Anyone" is required because the Python side posts here with no
// Google auth of its own -- the URL itself (long, unguessable) is the
// only thing gating access, which is the standard tradeoff for this
// kind of personal single-sheet webhook.
//
// It also keeps one tab per Pokedex type ("Pokedex Shiny", ...) up to date
// for tools/pokedex_sheet.py. Those are the only tabs it creates, and it
// writes to nothing but them and "Friendship Logging".
//
// After changing this script: Deploy > Manage deployments > the pencil >
// Version "New version" > Deploy. That keeps the same URL.

// [Sheet column header, JSON field name from Python]
var FIELDS = [
  ["Timestamp", "timestamp"],
  ["Friend", "friend"],
  ["LuckyFriend", "lucky_friend"],
  ["Online", "online"],
  ["GiftFromThem", "gift_from_them"],
  ["GiftPendingFromMe", "gift_pending_from_me"],
  ["FriendshipTierEstimate", "hearts_relative_fill"],  // 0-5, fractional (e.g. 4.46 = tier 4/Best, 46% toward 5/Forever)
  ["GiftReceivedTime", "gift_received_time"],  // populated only when GiftFromThem is true
  ["LastOnlineTime", "last_online_time"],      // populated only when GiftFromThem is false
  ["GiftSent", "gift_sent"],
  ["Device", "device"],    // ADB serial the run used
  ["Account", "account"]   // OCR'd trainer name -- device and account aren't reliably 1:1
];

// Type as the game writes it -> its tab.
var POKEDEX_TABS = {
  "POK\u00c9MON": "Pokedex Normal",
  "SHINY": "Pokedex Shiny",
  "LUCKY": "Pokedex Lucky",
  "XXL": "Pokedex XXL",
  "XXS": "Pokedex XXS",
  "SHADOW": "Pokedex Shadow",
  "PURIFIED": "Pokedex Purified",
  "100%": "Pokedex 100%"
};
var POKEDEX_SIZE = 1025;
var POKEDEX_HEADER = ["Number", "Pokemon", "Region", "State"];

function answer(fields) {
  return ContentService.createTextOutput(JSON.stringify(fields))
    .setMimeType(ContentService.MimeType.JSON);
}

// Lets the PC see whether the deployed version knows the Pokedex. An older
// one would take its data for a friend and add an empty row.
function doGet() {
  return answer({status: "ok", pokedex: Object.keys(POKEDEX_TABS)});
}

function savePokedex(data) {
  var name = POKEDEX_TABS.hasOwnProperty(data.type) ? POKEDEX_TABS[data.type] : null;
  if (!name) return {status: "error", message: "unknown type " + data.type};
  var rows = data.rows;
  // The whole list, 1 and up, so nothing old can be left below it.
  var fits = Array.isArray(rows) && rows.length === POKEDEX_SIZE && data.account && rows.every(function(r, i) {
    return Array.isArray(r) && r.length === POKEDEX_HEADER.length && r[0] === i + 1;
  });
  if (!fits) return {status: "error", message: "incomplete data"};

  var lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    var book = SpreadsheetApp.getActiveSpreadsheet();
    for (var type in POKEDEX_TABS) {
      var tab = book.getSheetByName(POKEDEX_TABS[type]);
      var owner = tab && tab.getLastRow() > 0 ? tab.getRange(1, 6).getValue() : "";
      if (owner && owner !== data.account) {
        return {status: "error", message: "the tab " + POKEDEX_TABS[type] + " belongs to " + owner};
      }
    }
    var sheet = book.getSheetByName(name);
    if (sheet && sheet.getLastRow() > 0) {
      var top = sheet.getRange(1, 1, 1, 7).getValues()[0];
      var numbers = sheet.getRange(2, 1, Math.max(sheet.getLastRow() - 1, 1), 1).getValues();
      if (POKEDEX_HEADER.some(function(title, i) { return top[i] !== title; }) ||
          numbers.length < POKEDEX_SIZE ||
          numbers.some(function(r, i) { return r[0] !== (i < POKEDEX_SIZE ? i + 1 : ""); })) {
        return {status: "error", message: "the tab " + name + " holds something else"};
      }
    }
    if (!sheet) sheet = book.insertSheet(name, book.getNumSheets());
    var room = sheet.getMaxRows();  // a new tab has 1000 rows
    if (room < rows.length + 1) sheet.insertRowsAfter(room, rows.length + 1 - room);
    sheet.getRange(1, 1, rows.length + 1, POKEDEX_HEADER.length).setValues([POKEDEX_HEADER].concat(rows));
    // F1 and G1: whose it is and when it was read. Cut off before this, the
    // tab has no owner yet, and the next upload may still fill it.
    sheet.getRange(1, 6, 1, 2).setValues([[data.account, data.read]]);
    sheet.setFrozenRows(1);
    SpreadsheetApp.flush();
    return {status: "ok", tab: name, rows: rows.length};
  } finally {
    lock.releaseLock();
  }
}

function doPost(e) {
  var data = JSON.parse(e.postData.contents);
  if (data.kind === "pokedex") return answer(savePokedex(data));
  var sheet = SpreadsheetApp.getActiveSpreadsheet().getSheetByName("Friendship Logging");

  // Always enforce the header row (not just when the sheet is empty) --
  // otherwise rows from an earlier column layout leave a stale header
  // that no longer matches, and new data lands mislabeled.
  var headerRow = FIELDS.map(function(f) { return f[0]; });
  sheet.getRange(1, 1, 1, headerRow.length).setValues([headerRow]);

  var row = FIELDS.map(function(f) {
    var key = f[1];
    return (key in data) ? data[key] : "";
  });
  sheet.appendRow(row);

  return answer({status: "ok"});
}

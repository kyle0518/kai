use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use unicode_normalization::UnicodeNormalization;

type Key = [u8; 16];
fn key(text: &str) -> Key {
    let s: String = text
        .nfkc()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect();
    Sha256::digest(s.as_bytes())[..16].try_into().unwrap()
}

fn clean(line: &str, simp: &HashSet<char>) -> Option<String> {
    if line.len() < 12 || line.len() > 36000 {
        return None;
    }
    let mut han = 0;
    let mut punct = 0;
    let mut n = 0;
    let mut digits = 0;
    let mut run = 0;
    let mut prev = ' ';
    let mut spaces = 0;
    for c in line.chars() {
        n += 1;
        if ('㐀'..='䶿').contains(&c) || ('一'..='鿿').contains(&c) {
            if simp.contains(&c) {
                return None;
            }
            han += 1
        }
        if c.is_numeric() {
            digits += 1;
            if digits >= 8 {
                return None;
            }
        } else if !" ()-+（）　.－".contains(c) {
            digits = 0
        }
        match c {
            '。' | '！' | '？' | '!' | '?' | '…' | '」' | '”' => punct += 1,
            ' ' | '\t' | '　' => spaces += 1,
            '@' | '＠' | '�' | '|' | '<' | '>' | '■' | '◆' | '★' | '※' | '▼' | '●' | '█' | '→' => {
                return None
            }
            _ if c.is_control() => return None,
            _ => (),
        }
        if prev == c {
            run += 1;
            if run >= 7 {
                return None;
            }
        } else {
            run = 0;
            prev = c
        }
    }
    if han < 4
        || han * 100 < 54 * n
        || spaces * 9 > n
        || (punct == 0 && !line.ends_with(['，', '：', ',', '、']))
    {
        return None;
    }
    if line.matches('、').count() * 16 > n && line.matches('、').count() > 4 {
        return None;
    }
    const BAD: &[&str] = &[
        "http",
        "www.",
        "REDACTED",
        "[URL",
        "訂閱",
        "廣告",
        "版權所有",
        "著作權聲明",
        "隱私權",
        "隱私政策",
        "使用條款",
        "服務條款",
        "使用本網站",
        "會員登入",
        "註冊會員",
        "未經授權",
        "禁止轉載",
        "不得轉載",
        "加入購物車",
        "立即購買",
        "免運",
        "優惠碼",
        "點擊",
        "按讚",
        "粉絲專頁",
        "加入好友",
        "歡迎光臨",
        "聯絡電話",
        "聯絡地址",
        "客服專線",
        "聯絡我們",
        "連絡我們",
        "電話：",
        "電話:",
        "地址：",
        "地址:",
        "手機：",
        "Line ID",
        "LINE ID",
        "在線閱讀",
        "最新章節",
        "本章未完",
        "上一章",
        "下一章",
        "更多文章",
        "下一篇",
        "上一篇",
        "推薦文章",
        "延伸閱讀",
        "您可以",
        "相關文章",
        "留言板",
        "發表於",
        "發表評論",
        "發表留言",
        "發佈於",
        "登入後",
        "複製連結",
        "瀏覽次數",
        "分享至",
        "閱讀全文",
        "維基百科",
        "編輯原始碼",
        "{{",
        "[[",
        "博彩",
        "娛樂城",
        "六合彩",
        "線上賭場",
        "加賴",
        "外送茶",
    ];
    if BAD.iter().any(|x| line.contains(x)) {
        return None;
    }
    Some(line.nfc().collect())
}

fn main() {
    let base = PathBuf::from("data/zh-tw");
    let root = base.join("prepared/web-staging-v1");
    std::fs::create_dir_all(&root).unwrap();
    let manifest: Value = serde_json::from_reader(
        std::fs::File::open(base.join("prepared/wiki-zh-hant-v1/manifest.json")).unwrap(),
    )
    .unwrap();
    let simp = manifest["markers"].as_str().unwrap().chars().collect();
    let mut seen: HashSet<Key> = HashSet::new();
    for l in io::stdin().lock().lines() {
        seen.insert(key(&l.unwrap()));
    }
    eprintln!("Wiki fingerprints {}", seen.len());
    for file in std::env::args().skip(1) {
        let input = PathBuf::from(&file);
        let dest = root.join(input.file_name().unwrap());
        let temp = dest.with_extension("part");
        let mut decoder = Command::new("zstd")
            .args(["-dcq", &file])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut encoder = Command::new("zstd")
            .args(["-1q", "-c"])
            .stdin(Stdio::piped())
            .stdout(std::fs::File::create(&temp).unwrap())
            .spawn()
            .unwrap();
        let mut out = io::BufWriter::new(encoder.stdin.take().unwrap());
        let mut kept = 0;
        let mut bytes = 0;
        for (row, raw) in io::BufReader::new(decoder.stdout.take().unwrap())
            .lines()
            .enumerate()
        {
            let item: Value = serde_json::from_str(&raw.unwrap()).unwrap();
            let text = item["text"].as_str().unwrap();
            if text.len() < 540 || text.len() > 300000 {
                continue;
            }
            let mut lines = Vec::new();
            let mut keys = HashSet::new();
            let mut shared = 0;
            for line in text.lines().filter_map(|l| clean(l.trim(), &simp)) {
                let id = key(&line);
                if seen.contains(&id) || !keys.insert(id) {
                    shared += line.len();
                    continue;
                }
                lines.push(line);
            }
            let body = lines.join("\n");
            if body.len() < 540
                || body.len() * 4 < text.len()
                || shared > body.len()
                || body.matches(['。', '！', '？', '!', '?']).count() < 2
            {
                continue;
            }
            seen.extend(keys);
            bytes += body.len();
            kept += 1;
            writeln!(out, "{}", json!([row, item["source"], body])).unwrap();
        }
        drop(out);
        assert!(decoder.wait().unwrap().success() && encoder.wait().unwrap().success());
        if dest.exists() {
            assert!(Command::new("cmp")
                .arg(&temp)
                .arg(&dest)
                .status()
                .unwrap()
                .success());
            std::fs::remove_file(temp).unwrap()
        } else {
            std::fs::rename(temp, dest).unwrap()
        }
        eprintln!(
            "{} kept={} bytes={} fingerprints={}",
            file,
            kept,
            bytes,
            seen.len()
        );
    }
}

#[cfg(test)]
mod tests;

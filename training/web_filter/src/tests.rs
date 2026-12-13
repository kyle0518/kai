use super::*;

#[test]
fn preserves_dialogue_and_rejects_noise() {
    let simp = HashSet::from(['这']);
    assert!(clean("我改變主意了。", &simp).is_some());
    assert!(clean("这个地方太吵了。", &simp).is_none());
    assert!(clean("我們的客服是０９１２－３４５－６７８。", &simp).is_none());
    assert!(clean("歡迎光臨我們的網站。", &simp).is_none());
    assert!(clean("這是我們最新的文章，請到https://example.com查看。", &simp).is_none());
}

#[test]
fn normalized_duplicates() {
    assert_eq!(key("ＡＢＣ！這是測試。"), key("abc 這是測試"));
    assert_ne!(key("我願意"), key("我不願意"));
}

//! Desktop light/dark preference for the "System" theme setting.
//!
//! GTK 4.14 does not read the desktop's color-scheme preference by itself
//! (GTK 4.20 and libadwaita do). Its `gtk-application-prefer-dark-theme`
//! property is an application override that modern desktops leave `false`,
//! and dark theme names such as `Yaru-dark` are usually not installed inside a
//! Flatpak or `AppImage`, so GTK falls back to a light theme. Without this module
//! "System" therefore resolved to Light on a desktop set to dark mode.
//!
//! The XDG desktop portal publishes the preference as `color-scheme` in the
//! `org.freedesktop.appearance` namespace on GNOME, KDE, and other desktops,
//! and is reachable from Flatpak, `AppImage`, and native builds alike. The value
//! is read once at startup (so the first frame already uses the right theme)
//! and then followed through the portal's `SettingChanged` signal.

use gtk::gio;
use gtk::glib;
use gtk::prelude::*;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

const PORTAL_NAME: &str = "org.freedesktop.portal.Desktop";
const PORTAL_PATH: &str = "/org/freedesktop/portal/desktop";
const PORTAL_INTERFACE: &str = "org.freedesktop.portal.Settings";
const APPEARANCE_NAMESPACE: &str = "org.freedesktop.appearance";
const COLOR_SCHEME_KEY: &str = "color-scheme";
/// Startup read timeout. A healthy portal answers in milliseconds; the bound
/// keeps a stalled portal from delaying the first window noticeably.
const STARTUP_READ_TIMEOUT_MS: i32 = 500;

/// Desktop color-scheme preference as published by the portal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ColorScheme {
    NoPreference,
    Dark,
    Light,
}

impl ColorScheme {
    /// `Some(dark)` for an explicit preference, `None` to defer to fallbacks.
    fn prefers_dark(self) -> Option<bool> {
        match self {
            Self::Dark => Some(true),
            Self::Light => Some(false),
            Self::NoPreference => None,
        }
    }
}

thread_local! {
    /// Portal preference: `Some(true)` dark, `Some(false)` light, `None` when
    /// the portal is unavailable or reports no preference. GTK state is
    /// main-thread only, so a thread-local matches its threading model.
    static PORTAL_PREFERS_DARK: Cell<Option<bool>> = const { Cell::new(None) };
    /// Keeps the portal proxy, and with it the change subscription, alive.
    static PORTAL_PROXY: RefCell<Option<gio::DBusProxy>> = const { RefCell::new(None) };
    /// Host callback run when the system preference may have changed.
    static ON_CHANGE: RefCell<Option<Rc<dyn Fn()>>> = const { RefCell::new(None) };
}

/// Connect to the portal and read the current preference.
///
/// Safe to call more than once; later calls do nothing. Failure (no session
/// bus, no portal, or an old portal without the setting) leaves the GTK-based
/// fallback in effect.
pub(crate) fn init() {
    // `install_resources` and `watch` both call this; only the first connects.
    if PORTAL_PROXY.with_borrow(Option::is_some) {
        return;
    }
    // The proxy is created synchronously because the first stylesheet is built
    // right after this returns. The Settings interface has no D-Bus properties
    // worth caching, so property loading is skipped to save a round trip.
    let Ok(proxy) = gio::DBusProxy::for_bus_sync(
        gio::BusType::Session,
        gio::DBusProxyFlags::DO_NOT_LOAD_PROPERTIES,
        None,
        PORTAL_NAME,
        PORTAL_PATH,
        PORTAL_INTERFACE,
        gio::Cancellable::NONE,
    ) else {
        return;
    };
    PORTAL_PREFERS_DARK.set(read_color_scheme(&proxy));
    // `connect_local` rather than `connect_g_signal`: the typed helper demands
    // a `Send + Sync` closure, but the change callback reaches main-thread GTK
    // state. The proxy was created on the main thread, so its signals are
    // delivered there. The `g-signal` arguments are: proxy, sender name,
    // signal name, and the signal's parameter tuple.
    proxy.connect_local("g-signal", false, |values| {
        let signal = values.get(2).and_then(|value| value.get::<String>().ok());
        let parameters = values
            .get(3)
            .and_then(|value| value.get::<glib::Variant>().ok());
        if let (Some(signal), Some(parameters)) = (signal, parameters) {
            if signal == "SettingChanged" {
                if let Some(scheme) = changed_color_scheme(&parameters) {
                    PORTAL_PREFERS_DARK.set(scheme.prefers_dark());
                    notify();
                }
            }
        }
        None
    });
    // Storing the proxy keeps the subscription alive for the app's lifetime.
    PORTAL_PROXY.set(Some(proxy));
}

/// Register `callback` for preference changes from the portal or from GTK.
pub(crate) fn watch(callback: impl Fn() + 'static) {
    init();
    // The viewer has one main window, so a single callback slot is enough;
    // registering again replaces the previous callback.
    ON_CHANGE.set(Some(Rc::new(callback)));
    // GTK-side signals still matter where no portal exists, for example a
    // settings.ini override or a theme switch on an older desktop.
    if let Some(settings) = gtk::Settings::default() {
        settings.connect_gtk_application_prefer_dark_theme_notify(|_| notify());
        settings.connect_gtk_theme_name_notify(|_| notify());
    }
}

/// Whether the desktop currently prefers a dark appearance.
pub(crate) fn prefers_dark() -> bool {
    let settings = gtk::Settings::default();
    // `GTK_THEME` overrides the configured theme for this process, so when it
    // is set it is the theme name GTK actually uses.
    let theme_name = std::env::var("GTK_THEME").ok().or_else(|| {
        settings
            .as_ref()
            .and_then(|settings| settings.gtk_theme_name().map(String::from))
    });
    resolve(
        PORTAL_PREFERS_DARK.get(),
        settings.is_some_and(|settings| settings.is_gtk_application_prefer_dark_theme()),
        theme_name.as_deref(),
    )
}

/// Run the registered change callback, if any.
fn notify() {
    // Clone the `Rc` out before calling so the callback runs without the
    // thread-local borrowed; it may re-enter this module (for example through
    // `prefers_dark` while re-applying the theme).
    if let Some(callback) = ON_CHANGE.with_borrow(Clone::clone) {
        callback();
    }
}

/// Combine the available signals, most authoritative first.
///
/// An explicit portal preference wins. Otherwise GTK's dark override, then a
/// theme name with a dark variant (`Name-dark` or `GTK_THEME=Name:dark`).
fn resolve(portal: Option<bool>, prefer_dark_property: bool, theme_name: Option<&str>) -> bool {
    if let Some(dark) = portal {
        return dark;
    }
    prefer_dark_property
        || theme_name.is_some_and(|name| {
            let name = name.to_ascii_lowercase();
            name.ends_with("-dark") || name.ends_with(":dark")
        })
}

/// Read `color-scheme`, preferring `ReadOne` (portal version 2) and falling
/// back to the deprecated `Read` that older portals still provide.
fn read_color_scheme(proxy: &gio::DBusProxy) -> Option<bool> {
    let arguments = (APPEARANCE_NAMESPACE, COLOR_SCHEME_KEY).to_variant();
    ["ReadOne", "Read"]
        .into_iter()
        .find_map(|method| {
            proxy
                .call_sync(
                    method,
                    Some(&arguments),
                    gio::DBusCallFlags::NONE,
                    STARTUP_READ_TIMEOUT_MS,
                    gio::Cancellable::NONE,
                )
                .ok()
                .map(|reply| color_scheme(&reply))
        })
        .and_then(ColorScheme::prefers_dark)
}

/// Parameters of `SettingChanged(s namespace, s key, v value)`.
///
/// Returns `None` for other settings and the new scheme for a color-scheme
/// change, which may itself be "no preference".
fn changed_color_scheme(parameters: &glib::Variant) -> Option<ColorScheme> {
    let (namespace, key, value) = parameters.get::<(String, String, glib::Variant)>()?;
    (namespace == APPEARANCE_NAMESPACE && key == COLOR_SCHEME_KEY).then(|| color_scheme(&value))
}

/// Map a portal color-scheme value: 1 prefers dark, 2 prefers light, and
/// 0 or anything unexpected means no preference.
///
/// Replies wrap the `u32` in one or more variant and tuple layers (`ReadOne`
/// returns `(v)`, `Read` returns `(v)` holding another `v`), so containers are
/// unwrapped first.
fn color_scheme(value: &glib::Variant) -> ColorScheme {
    let mut value = value.clone();
    loop {
        // `as_variant` asserts on non-variant values, so check the type first.
        // A variant always holds a value, but break rather than loop forever
        // if GLib ever reports otherwise.
        if value.type_() == glib::VariantTy::VARIANT {
            match value.as_variant() {
                Some(inner) => value = inner,
                None => break,
            }
        } else if value.is_container() && value.n_children() == 1 {
            value = value.child_value(0);
        } else {
            break;
        }
    }
    match value.get::<u32>() {
        Some(1) => ColorScheme::Dark,
        Some(2) => ColorScheme::Light,
        _ => ColorScheme::NoPreference,
    }
}

#[cfg(test)]
mod tests {
    use super::{changed_color_scheme, color_scheme, resolve, ColorScheme};
    use gtk::glib::{self, prelude::*};

    #[test]
    fn portal_values_map_to_dark_light_or_no_preference() {
        assert_eq!(color_scheme(&1_u32.to_variant()), ColorScheme::Dark);
        assert_eq!(color_scheme(&2_u32.to_variant()), ColorScheme::Light);
        assert_eq!(color_scheme(&0_u32.to_variant()), ColorScheme::NoPreference);
        assert_eq!(
            color_scheme(&"dark".to_variant()),
            ColorScheme::NoPreference
        );
        assert_eq!(ColorScheme::Dark.prefers_dark(), Some(true));
        assert_eq!(ColorScheme::Light.prefers_dark(), Some(false));
        assert_eq!(ColorScheme::NoPreference.prefers_dark(), None);
    }

    #[test]
    fn portal_replies_are_unwrapped_for_read_one_and_legacy_read() {
        let inner = glib::Variant::from_variant(&1_u32.to_variant());
        // ReadOne: (v)
        let read_one = glib::Variant::tuple_from_iter([inner.clone()]);
        assert_eq!(color_scheme(&read_one), ColorScheme::Dark);
        // Read: (v) whose v holds another v
        let read = glib::Variant::tuple_from_iter([glib::Variant::from_variant(&inner)]);
        assert_eq!(color_scheme(&read), ColorScheme::Dark);
    }

    #[test]
    fn setting_changed_signal_filters_other_settings() {
        let value = glib::Variant::from_variant(&2_u32.to_variant());
        let change = |namespace: &str, key: &str| {
            glib::Variant::tuple_from_iter([
                namespace.to_variant(),
                key.to_variant(),
                value.clone(),
            ])
        };
        assert_eq!(
            changed_color_scheme(&change("org.freedesktop.appearance", "color-scheme")),
            Some(ColorScheme::Light)
        );
        assert_eq!(
            changed_color_scheme(&change("org.freedesktop.appearance", "accent-color")),
            None
        );
        assert_eq!(
            changed_color_scheme(&change("org.gnome.desktop", "color-scheme")),
            None
        );
    }

    #[test]
    fn explicit_portal_preference_overrides_gtk_fallbacks() {
        assert!(resolve(Some(true), false, Some("Adwaita")));
        assert!(!resolve(Some(false), true, Some("Yaru-dark")));
        assert!(resolve(None, true, None));
        assert!(resolve(None, false, Some("Yaru-dark")));
        assert!(resolve(None, false, Some("Adwaita:dark")));
        assert!(!resolve(None, false, Some("Adwaita")));
        assert!(!resolve(None, false, None));
    }
}

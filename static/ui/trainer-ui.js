//#region ../../../../../Volumes/TaterSpeed/Taters/microWakeWord-Trainer-Nvidia-Docker/frontend/node_modules/@vue/shared/dist/shared.esm-bundler.js
// @__NO_SIDE_EFFECTS__
function e(e) {
	let t = /* @__PURE__ */ Object.create(null);
	for (let n of e.split(",")) t[n] = 1;
	return (e) => e in t;
}
var t = {}, n = [], r = () => {}, i = () => !1, a = (e) => e.charCodeAt(0) === 111 && e.charCodeAt(1) === 110 && (e.charCodeAt(2) > 122 || e.charCodeAt(2) < 97), o = (e) => e.startsWith("onUpdate:"), s = Object.assign, c = (e, t) => {
	let n = e.indexOf(t);
	n > -1 && e.splice(n, 1);
}, l = Object.prototype.hasOwnProperty, u = (e, t) => l.call(e, t), d = Array.isArray, f = (e) => x(e) === "[object Map]", p = (e) => x(e) === "[object Set]", m = (e) => x(e) === "[object Date]", h = (e) => typeof e == "function", g = (e) => typeof e == "string", _ = (e) => typeof e == "symbol", v = (e) => typeof e == "object" && !!e, y = (e) => (v(e) || h(e)) && h(e.then) && h(e.catch), b = Object.prototype.toString, x = (e) => b.call(e), S = (e) => x(e).slice(8, -1), C = (e) => x(e) === "[object Object]", w = (e) => g(e) && e !== "NaN" && e[0] !== "-" && "" + parseInt(e, 10) === e, ee = /* @__PURE__ */ e(",key,ref,ref_for,ref_key,onVnodeBeforeMount,onVnodeMounted,onVnodeBeforeUpdate,onVnodeUpdated,onVnodeBeforeUnmount,onVnodeUnmounted"), T = (e) => {
	let t = /* @__PURE__ */ Object.create(null);
	return ((n) => t[n] || (t[n] = e(n)));
}, E = /-\w/g, D = T((e) => e.replace(E, (e) => e.slice(1).toUpperCase())), te = /\B([A-Z])/g, O = T((e) => e.replace(te, "-$1").toLowerCase()), ne = T((e) => e.charAt(0).toUpperCase() + e.slice(1)), k = T((e) => e ? `on${ne(e)}` : ""), A = (e, t) => !Object.is(e, t), re = (e, ...t) => {
	for (let n = 0; n < e.length; n++) e[n](...t);
}, j = (e, t, n, r = !1) => {
	Object.defineProperty(e, t, {
		configurable: !0,
		enumerable: !1,
		writable: r,
		value: n
	});
}, ie = (e) => {
	let t = parseFloat(e);
	return isNaN(t) ? e : t;
}, ae = (e) => {
	let t = g(e) ? Number(e) : NaN;
	return isNaN(t) ? e : t;
}, oe, se = () => oe ||= typeof globalThis < "u" ? globalThis : typeof self < "u" ? self : typeof window < "u" ? window : typeof global < "u" ? global : {};
function ce(e) {
	if (d(e)) {
		let t = {};
		for (let n = 0; n < e.length; n++) {
			let r = e[n], i = g(r) ? fe(r) : ce(r);
			if (i) for (let e in i) t[e] = i[e];
		}
		return t;
	}
	if (g(e) || v(e)) return e;
}
var le = /;(?![^(]*\))/g, ue = /:([^]+)/, de = /\/\*[^]*?\*\//g;
function fe(e) {
	let t = {};
	return e.replace(de, "").split(le).forEach((e) => {
		if (e) {
			let n = e.split(ue);
			n.length > 1 && (t[n[0].trim()] = n[1].trim());
		}
	}), t;
}
function M(e) {
	let t = "";
	if (g(e)) t = e;
	else if (d(e)) for (let n = 0; n < e.length; n++) {
		let r = M(e[n]);
		r && (t += r + " ");
	}
	else if (v(e)) for (let n in e) e[n] && (t += n + " ");
	return t.trim();
}
var pe = "itemscope,allowfullscreen,formnovalidate,ismap,nomodule,novalidate,readonly", me = /* @__PURE__ */ e(pe);
pe + "";
function he(e) {
	return !!e || e === "";
}
function ge(e, t) {
	if (e.length !== t.length) return !1;
	let n = !0;
	for (let r = 0; n && r < e.length; r++) n = _e(e[r], t[r]);
	return n;
}
function _e(e, t) {
	if (e === t) return !0;
	let n = m(e), r = m(t);
	if (n || r) return n && r ? e.getTime() === t.getTime() : !1;
	if (n = _(e), r = _(t), n || r) return e === t;
	if (n = d(e), r = d(t), n || r) return n && r ? ge(e, t) : !1;
	if (n = v(e), r = v(t), n || r) {
		if (!n || !r || Object.keys(e).length !== Object.keys(t).length) return !1;
		for (let n in e) {
			let r = e.hasOwnProperty(n), i = t.hasOwnProperty(n);
			if (r && !i || !r && i || !_e(e[n], t[n])) return !1;
		}
	}
	return String(e) === String(t);
}
function ve(e, t) {
	return e.findIndex((e) => _e(e, t));
}
var ye = (e) => !!(e && e.__v_isRef === !0), N = (e) => g(e) ? e : e == null ? "" : d(e) || v(e) && (e.toString === b || !h(e.toString)) ? ye(e) ? N(e.value) : JSON.stringify(e, be, 2) : String(e), be = (e, t) => ye(t) ? be(e, t.value) : f(t) ? { [`Map(${t.size})`]: [...t.entries()].reduce((e, [t, n], r) => (e[xe(t, r) + " =>"] = n, e), {}) } : p(t) ? { [`Set(${t.size})`]: [...t.values()].map((e) => xe(e)) } : _(t) ? xe(t) : v(t) && !d(t) && !C(t) ? String(t) : t, xe = (e, t = "") => _(e) ? `Symbol(${e.description ?? t})` : e, Se, Ce = class {
	constructor(e = !1) {
		this.detached = e, this._active = !0, this._on = 0, this.effects = [], this.cleanups = [], this._isPaused = !1, this._warnOnRun = !0, this.__v_skip = !0, !e && Se && (Se.active ? (this.parent = Se, this.index = (Se.scopes || (Se.scopes = [])).push(this) - 1) : (this._active = !1, this._warnOnRun = !1));
	}
	get active() {
		return this._active;
	}
	pause() {
		if (this._active) {
			this._isPaused = !0;
			let e, t;
			if (this.scopes) {
				let n = this.scopes.slice();
				for (e = 0, t = n.length; e < t; e++) n[e].pause();
			}
			for (e = 0, t = this.effects.length; e < t; e++) this.effects[e].pause();
		}
	}
	resume() {
		if (this._active && this._isPaused) {
			this._isPaused = !1;
			let e, t;
			if (this.scopes) {
				let n = this.scopes.slice();
				for (e = 0, t = n.length; e < t; e++) n[e].resume();
			}
			let n = this.effects.slice();
			for (e = 0, t = n.length; e < t; e++) n[e].resume();
		}
	}
	run(e) {
		if (this._active) {
			let t = Se;
			try {
				return Se = this, e();
			} finally {
				Se = t;
			}
		}
	}
	on() {
		++this._on === 1 && (this.prevScope = Se, Se = this);
	}
	off() {
		if (this._on > 0 && --this._on === 0) {
			if (Se === this) Se = this.prevScope;
			else {
				let e = Se;
				for (; e;) {
					if (e.prevScope === this) {
						e.prevScope = this.prevScope;
						break;
					}
					e = e.prevScope;
				}
			}
			this.prevScope = void 0;
		}
	}
	stop(e) {
		if (this._active) {
			this._active = !1;
			let t, n;
			for (t = 0, n = this.effects.length; t < n; t++) this.effects[t].stop();
			for (this.effects.length = 0, t = 0, n = this.cleanups.length; t < n; t++) this.cleanups[t]();
			if (this.cleanups.length = 0, this.scopes) {
				let e = this.scopes.slice();
				for (t = 0, n = e.length; t < n; t++) e[t].stop(!0);
				this.scopes.length = 0;
			}
			if (!this.detached && this.parent && !e) {
				let e = this.parent.scopes.pop();
				e && e !== this && (this.parent.scopes[this.index] = e, e.index = this.index);
			}
			this.parent = void 0;
		}
	}
};
function we() {
	return Se;
}
var P, Te = /* @__PURE__ */ new WeakSet(), Ee = class {
	constructor(e) {
		this.fn = e, this.deps = void 0, this.depsTail = void 0, this.flags = 5, this.next = void 0, this.cleanup = void 0, this.scheduler = void 0, Se && (Se.active ? Se.effects.push(this) : this.flags &= -2);
	}
	pause() {
		this.flags |= 64;
	}
	resume() {
		this.flags & 64 && (this.flags &= -65, Te.has(this) && (Te.delete(this), this.trigger()));
	}
	notify() {
		this.flags & 2 && !(this.flags & 32) || this.flags & 8 || Ae(this);
	}
	run() {
		if (!(this.flags & 1)) return this.fn();
		this.flags |= 2, Ue(this), Ne(this);
		let e = P, t = ze;
		P = this, ze = !0;
		try {
			return this.fn();
		} finally {
			Pe(this), P = e, ze = t, this.flags &= -3;
		}
	}
	stop() {
		if (this.flags & 1) {
			for (let e = this.deps; e; e = e.nextDep) Le(e);
			this.deps = this.depsTail = void 0, Ue(this), this.onStop && this.onStop(), this.flags &= -2;
		}
	}
	trigger() {
		this.flags & 64 ? Te.add(this) : this.scheduler ? this.scheduler() : this.runIfDirty();
	}
	runIfDirty() {
		Fe(this) && this.run();
	}
	get dirty() {
		return Fe(this);
	}
}, De = 0, Oe, ke;
function Ae(e, t = !1) {
	if (e.flags |= 8, t) {
		e.next = ke, ke = e;
		return;
	}
	e.next = Oe, Oe = e;
}
function je() {
	De++;
}
function Me() {
	if (--De > 0) return;
	if (ke) {
		let e = ke;
		for (ke = void 0; e;) {
			let t = e.next;
			e.next = void 0, e.flags &= -9, e = t;
		}
	}
	let e;
	for (; Oe;) {
		let t = Oe;
		for (Oe = void 0; t;) {
			let n = t.next;
			if (t.next = void 0, t.flags &= -9, t.flags & 1) try {
				t.trigger();
			} catch (t) {
				e ||= t;
			}
			t = n;
		}
	}
	if (e) throw e;
}
function Ne(e) {
	for (let t = e.deps; t; t = t.nextDep) t.version = -1, t.prevActiveLink = t.dep.activeLink, t.dep.activeLink = t;
}
function Pe(e) {
	let t, n = e.depsTail, r = n;
	for (; r;) {
		let e = r.prevDep;
		r.version === -1 ? (r === n && (n = e), Le(r), Re(r)) : t = r, r.dep.activeLink = r.prevActiveLink, r.prevActiveLink = void 0, r = e;
	}
	e.deps = t, e.depsTail = n;
}
function Fe(e) {
	for (let t = e.deps; t; t = t.nextDep) if (t.dep.version !== t.version || t.dep.computed && (Ie(t.dep.computed) || t.dep.version !== t.version)) return !0;
	return !!e._dirty;
}
function Ie(e) {
	if (e.flags & 4 && !(e.flags & 16) || (e.flags &= -17, e.globalVersion === We) || (e.globalVersion = We, !e.isSSR && e.flags & 128 && (!e.deps && !e._dirty || !Fe(e)))) return;
	e.flags |= 2;
	let t = e.dep, n = P, r = ze;
	P = e, ze = !0;
	try {
		Ne(e);
		let n = e.fn(e._value);
		(t.version === 0 || A(n, e._value)) && (e.flags |= 128, e._value = n, t.version++);
	} catch (e) {
		throw t.version++, e;
	} finally {
		P = n, ze = r, Pe(e), e.flags &= -3;
	}
}
function Le(e, t = !1) {
	let { dep: n, prevSub: r, nextSub: i } = e;
	if (r && (r.nextSub = i, e.prevSub = void 0), i && (i.prevSub = r, e.nextSub = void 0), n.subs === e && (n.subs = r, !r && n.computed)) {
		n.computed.flags &= -5;
		for (let e = n.computed.deps; e; e = e.nextDep) Le(e, !0);
	}
	!t && !--n.sc && n.map && n.map.delete(n.key);
}
function Re(e) {
	let { prevDep: t, nextDep: n } = e;
	t && (t.nextDep = n, e.prevDep = void 0), n && (n.prevDep = t, e.nextDep = void 0);
}
var ze = !0, Be = [];
function Ve() {
	Be.push(ze), ze = !1;
}
function He() {
	let e = Be.pop();
	ze = e === void 0 || e;
}
function Ue(e) {
	let { cleanup: t } = e;
	if (e.cleanup = void 0, t) {
		let e = P;
		P = void 0;
		try {
			t();
		} finally {
			P = e;
		}
	}
}
var We = 0, Ge = class {
	constructor(e, t) {
		this.sub = e, this.dep = t, this.version = t.version, this.nextDep = this.prevDep = this.nextSub = this.prevSub = this.prevActiveLink = void 0;
	}
}, Ke = class {
	constructor(e) {
		this.computed = e, this.version = 0, this.activeLink = void 0, this.subs = void 0, this.map = void 0, this.key = void 0, this.sc = 0, this.__v_skip = !0;
	}
	track(e) {
		if (!P || !ze || P === this.computed) return;
		let t = this.activeLink;
		if (t === void 0 || t.sub !== P) t = this.activeLink = new Ge(P, this), P.deps ? (t.prevDep = P.depsTail, P.depsTail.nextDep = t, P.depsTail = t) : P.deps = P.depsTail = t, qe(t);
		else if (t.version === -1 && (t.version = this.version, t.nextDep)) {
			let e = t.nextDep;
			e.prevDep = t.prevDep, t.prevDep && (t.prevDep.nextDep = e), t.prevDep = P.depsTail, t.nextDep = void 0, P.depsTail.nextDep = t, P.depsTail = t, P.deps === t && (P.deps = e);
		}
		return t;
	}
	trigger(e) {
		this.version++, We++, this.notify(e);
	}
	notify(e) {
		je();
		try {
			for (let e = this.subs; e; e = e.prevSub) e.sub.notify() && e.sub.dep.notify();
		} finally {
			Me();
		}
	}
};
function qe(e) {
	if (e.dep.sc++, e.sub.flags & 4) {
		let t = e.dep.computed;
		if (t && !e.dep.subs) {
			t.flags |= 20;
			for (let e = t.deps; e; e = e.nextDep) qe(e);
		}
		let n = e.dep.subs;
		n !== e && (e.prevSub = n, n && (n.nextSub = e)), e.dep.subs = e;
	}
}
var Je = /* @__PURE__ */ new WeakMap(), Ye = /* @__PURE__ */ Symbol(""), Xe = /* @__PURE__ */ Symbol(""), Ze = /* @__PURE__ */ Symbol("");
function Qe(e, t, n) {
	if (ze && P) {
		let t = Je.get(e);
		t || Je.set(e, t = /* @__PURE__ */ new Map());
		let r = t.get(n);
		r || (t.set(n, r = new Ke()), r.map = t, r.key = n), r.track();
	}
}
function $e(e, t, n, r, i, a) {
	let o = Je.get(e);
	if (!o) {
		We++;
		return;
	}
	let s = (e) => {
		e && e.trigger();
	};
	if (je(), t === "clear") o.forEach(s);
	else {
		let i = d(e), a = i && w(n);
		if (i && n === "length") {
			let e = Number(r);
			o.forEach((t, n) => {
				(n === "length" || n === Ze || !_(n) && n >= e) && s(t);
			});
		} else switch ((n !== void 0 || o.has(void 0)) && s(o.get(n)), a && s(o.get(Ze)), t) {
			case "add":
				i ? a && s(o.get("length")) : (s(o.get(Ye)), f(e) && s(o.get(Xe)));
				break;
			case "delete":
				i || (s(o.get(Ye)), f(e) && s(o.get(Xe)));
				break;
			case "set": f(e) && s(o.get(Ye));
		}
	}
	Me();
}
function et(e) {
	let t = /* @__PURE__ */ F(e);
	return t === e ? t : (Qe(t, "iterate", Ze), /* @__PURE__ */ zt(e) ? t : t.map(Ht));
}
function tt(e) {
	return Qe(e = /* @__PURE__ */ F(e), "iterate", Ze), e;
}
function nt(e, t) {
	return /* @__PURE__ */ Rt(e) ? Ut(/* @__PURE__ */ Lt(e) ? Ht(t) : t) : Ht(t);
}
var rt = {
	__proto__: null,
	[Symbol.iterator]() {
		return it(this, Symbol.iterator, (e) => nt(this, e));
	},
	concat(...e) {
		return et(this).concat(...e.map((e) => d(e) ? et(e) : e));
	},
	entries() {
		return it(this, "entries", (e) => (e[1] = nt(this, e[1]), e));
	},
	every(e, t) {
		return ot(this, "every", e, t, void 0, arguments);
	},
	filter(e, t) {
		return ot(this, "filter", e, t, (e) => e.map((e) => nt(this, e)), arguments);
	},
	find(e, t) {
		return ot(this, "find", e, t, (e) => nt(this, e), arguments);
	},
	findIndex(e, t) {
		return ot(this, "findIndex", e, t, void 0, arguments);
	},
	findLast(e, t) {
		return ot(this, "findLast", e, t, (e) => nt(this, e), arguments);
	},
	findLastIndex(e, t) {
		return ot(this, "findLastIndex", e, t, void 0, arguments);
	},
	forEach(e, t) {
		return ot(this, "forEach", e, t, void 0, arguments);
	},
	includes(...e) {
		return ct(this, "includes", e);
	},
	indexOf(...e) {
		return ct(this, "indexOf", e);
	},
	join(e) {
		return et(this).join(e);
	},
	lastIndexOf(...e) {
		return ct(this, "lastIndexOf", e);
	},
	map(e, t) {
		return ot(this, "map", e, t, void 0, arguments);
	},
	pop() {
		return lt(this, "pop");
	},
	push(...e) {
		return lt(this, "push", e);
	},
	reduce(e, ...t) {
		return st(this, "reduce", e, t);
	},
	reduceRight(e, ...t) {
		return st(this, "reduceRight", e, t);
	},
	shift() {
		return lt(this, "shift");
	},
	some(e, t) {
		return ot(this, "some", e, t, void 0, arguments);
	},
	splice(...e) {
		return lt(this, "splice", e);
	},
	toReversed() {
		return et(this).toReversed();
	},
	toSorted(e) {
		return et(this).toSorted(e);
	},
	toSpliced(...e) {
		return et(this).toSpliced(...e);
	},
	unshift(...e) {
		return lt(this, "unshift", e);
	},
	values() {
		return it(this, "values", (e) => nt(this, e));
	}
};
function it(e, t, n) {
	let r = tt(e), i = r[t]();
	return r !== e && !/* @__PURE__ */ zt(e) && (i._next = i.next, i.next = () => {
		let e = i._next();
		return e.done || (e.value = n(e.value)), e;
	}), i;
}
var at = Array.prototype;
function ot(e, t, n, r, i, a) {
	let o = tt(e), s = o !== e && !/* @__PURE__ */ zt(e), c = o[t];
	if (c !== at[t]) {
		let t = c.apply(e, a);
		return s ? Ht(t) : t;
	}
	let l = n;
	o !== e && (s ? l = function(t, r) {
		return n.call(this, nt(e, t), r, e);
	} : n.length > 2 && (l = function(t, r) {
		return n.call(this, t, r, e);
	}));
	let u = c.call(o, l, r);
	return s && i ? i(u) : u;
}
function st(e, t, n, r) {
	let i = tt(e), a = i !== e && !/* @__PURE__ */ zt(e), o = n, s = !1;
	i !== e && (a ? (s = r.length === 0, o = function(t, r, i) {
		return s && (s = !1, t = nt(e, t)), n.call(this, t, nt(e, r), i, e);
	}) : n.length > 3 && (o = function(t, r, i) {
		return n.call(this, t, r, i, e);
	}));
	let c = i[t](o, ...r);
	return s ? nt(e, c) : c;
}
function ct(e, t, n) {
	let r = /* @__PURE__ */ F(e);
	Qe(r, "iterate", Ze);
	let i = r[t](...n);
	return (i === -1 || i === !1) && /* @__PURE__ */ Bt(n[0]) ? (n[0] = /* @__PURE__ */ F(n[0]), r[t](...n)) : i;
}
function lt(e, t, n = []) {
	Ve(), je();
	let r = (/* @__PURE__ */ F(e))[t].apply(e, n);
	return Me(), He(), r;
}
var ut = /* @__PURE__ */ e("__proto__,__v_isRef,__isVue"), dt = new Set(/* @__PURE__ */ Object.getOwnPropertyNames(Symbol).filter((e) => e !== "arguments" && e !== "caller").map((e) => Symbol[e]).filter(_));
function ft(e) {
	_(e) || (e = String(e));
	let t = /* @__PURE__ */ F(this);
	return Qe(t, "has", e), t.hasOwnProperty(e);
}
var pt = class {
	constructor(e = !1, t = !1) {
		this._isReadonly = e, this._isShallow = t;
	}
	get(e, t, n) {
		if (t === "__v_skip") return e.__v_skip;
		let r = this._isReadonly, i = this._isShallow;
		if (t === "__v_isReactive") return !r;
		if (t === "__v_isReadonly") return r;
		if (t === "__v_isShallow") return i;
		if (t === "__v_raw") return n === (r ? i ? jt : At : i ? kt : Ot).get(e) || Object.getPrototypeOf(e) === Object.getPrototypeOf(n) ? e : void 0;
		let a = d(e);
		if (!r) {
			let e;
			if (a && (e = rt[t])) return e;
			if (t === "hasOwnProperty") return ft;
		}
		let o = Reflect.get(e, t, /* @__PURE__ */ Wt(e) ? e : n);
		if ((_(t) ? dt.has(t) : ut(t)) || (r || Qe(e, "get", t), i)) return o;
		if (/* @__PURE__ */ Wt(o)) {
			let e = a && w(t) ? o : o.value;
			return r && v(e) ? /* @__PURE__ */ Ft(e) : e;
		}
		return v(o) ? r ? /* @__PURE__ */ Ft(o) : /* @__PURE__ */ Nt(o) : o;
	}
}, mt = class extends pt {
	constructor(e = !1) {
		super(!1, e);
	}
	set(e, t, n, r) {
		let i = e[t], a = d(e) && w(t);
		if (!this._isShallow) {
			let e = /* @__PURE__ */ Rt(i);
			if (!/* @__PURE__ */ zt(n) && !/* @__PURE__ */ Rt(n) && (i = /* @__PURE__ */ F(i), n = /* @__PURE__ */ F(n)), !a && /* @__PURE__ */ Wt(i) && !/* @__PURE__ */ Wt(n)) return e || (i.value = n), !0;
		}
		let o = a ? Number(t) < e.length : u(e, t), s = Reflect.set(e, t, n, /* @__PURE__ */ Wt(e) ? e : r);
		return e === /* @__PURE__ */ F(r) && s && (o ? A(n, i) && $e(e, "set", t, n, i) : $e(e, "add", t, n)), s;
	}
	deleteProperty(e, t) {
		let n = u(e, t), r = e[t], i = Reflect.deleteProperty(e, t);
		return i && n && $e(e, "delete", t, void 0, r), i;
	}
	has(e, t) {
		let n = Reflect.has(e, t);
		return (!_(t) || !dt.has(t)) && Qe(e, "has", t), n;
	}
	ownKeys(e) {
		return Qe(e, "iterate", d(e) ? "length" : Ye), Reflect.ownKeys(e);
	}
}, ht = class extends pt {
	constructor(e = !1) {
		super(!0, e);
	}
	set(e, t) {
		return !0;
	}
	deleteProperty(e, t) {
		return !0;
	}
}, gt = /* @__PURE__ */ new mt(), _t = /* @__PURE__ */ new ht(), vt = /* @__PURE__ */ new mt(!0), yt = (e) => e, bt = (e) => Reflect.getPrototypeOf(e);
function xt(e, t, n) {
	return function(...r) {
		let i = this.__v_raw, a = /* @__PURE__ */ F(i), o = f(a), c = e === "entries" || e === Symbol.iterator && o, l = e === "keys" && o, u = i[e](...r), d = n ? yt : t ? Ut : Ht;
		return !t && Qe(a, "iterate", l ? Xe : Ye), s(Object.create(u), { next() {
			let { value: e, done: t } = u.next();
			return t ? {
				value: e,
				done: t
			} : {
				value: c ? [d(e[0]), d(e[1])] : d(e),
				done: t
			};
		} });
	};
}
function St(e) {
	return function(...t) {
		return e === "delete" ? !1 : e === "clear" ? void 0 : this;
	};
}
function Ct(e, t) {
	let n = {
		get(n) {
			let r = this.__v_raw, i = /* @__PURE__ */ F(r), a = /* @__PURE__ */ F(n);
			e || (A(n, a) && Qe(i, "get", n), Qe(i, "get", a));
			let { has: o } = bt(i), s = t ? yt : e ? Ut : Ht;
			if (o.call(i, n)) return s(r.get(n));
			if (o.call(i, a)) return s(r.get(a));
			r !== i && r.get(n);
		},
		get size() {
			let t = this.__v_raw;
			return !e && Qe(/* @__PURE__ */ F(t), "iterate", Ye), t.size;
		},
		has(t) {
			let n = this.__v_raw, r = /* @__PURE__ */ F(n), i = /* @__PURE__ */ F(t);
			return e || (A(t, i) && Qe(r, "has", t), Qe(r, "has", i)), t === i ? n.has(t) : n.has(t) || n.has(i);
		},
		forEach(n, r) {
			let i = this, a = i.__v_raw, o = /* @__PURE__ */ F(a), s = t ? yt : e ? Ut : Ht;
			return !e && Qe(o, "iterate", Ye), a.forEach((e, t) => n.call(r, s(e), s(t), i));
		}
	};
	return s(n, e ? {
		add: St("add"),
		set: St("set"),
		delete: St("delete"),
		clear: St("clear")
	} : {
		add(e) {
			let n = /* @__PURE__ */ F(this), r = bt(n), i = /* @__PURE__ */ F(e), a = !t && !/* @__PURE__ */ zt(e) && !/* @__PURE__ */ Rt(e) ? i : e;
			return r.has.call(n, a) || A(e, a) && r.has.call(n, e) || A(i, a) && r.has.call(n, i) || (n.add(a), $e(n, "add", a, a)), this;
		},
		set(e, n) {
			!t && !/* @__PURE__ */ zt(n) && !/* @__PURE__ */ Rt(n) && (n = /* @__PURE__ */ F(n));
			let r = /* @__PURE__ */ F(this), { has: i, get: a } = bt(r), o = i.call(r, e);
			o ||= (e = /* @__PURE__ */ F(e), i.call(r, e));
			let s = a.call(r, e);
			return r.set(e, n), o ? A(n, s) && $e(r, "set", e, n, s) : $e(r, "add", e, n), this;
		},
		delete(e) {
			let t = /* @__PURE__ */ F(this), { has: n, get: r } = bt(t), i = n.call(t, e);
			i ||= (e = /* @__PURE__ */ F(e), n.call(t, e));
			let a = r ? r.call(t, e) : void 0, o = t.delete(e);
			return i && $e(t, "delete", e, void 0, a), o;
		},
		clear() {
			let e = /* @__PURE__ */ F(this), t = e.size !== 0, n = e.clear();
			return t && $e(e, "clear", void 0, void 0, void 0), n;
		}
	}), [
		"keys",
		"values",
		"entries",
		Symbol.iterator
	].forEach((r) => {
		n[r] = xt(r, e, t);
	}), n;
}
function wt(e, t) {
	let n = Ct(e, t);
	return (t, r, i) => r === "__v_isReactive" ? !e : r === "__v_isReadonly" ? e : r === "__v_raw" ? t : Reflect.get(u(n, r) && r in t ? n : t, r, i);
}
var Tt = { get: /* @__PURE__ */ wt(!1, !1) }, Et = { get: /* @__PURE__ */ wt(!1, !0) }, Dt = { get: /* @__PURE__ */ wt(!0, !1) }, Ot = /* @__PURE__ */ new WeakMap(), kt = /* @__PURE__ */ new WeakMap(), At = /* @__PURE__ */ new WeakMap(), jt = /* @__PURE__ */ new WeakMap();
function Mt(e) {
	switch (e) {
		case "Object":
		case "Array": return 1;
		case "Map":
		case "Set":
		case "WeakMap":
		case "WeakSet": return 2;
		default: return 0;
	}
}
// @__NO_SIDE_EFFECTS__
function Nt(e) {
	return /* @__PURE__ */ Rt(e) ? e : It(e, !1, gt, Tt, Ot);
}
// @__NO_SIDE_EFFECTS__
function Pt(e) {
	return It(e, !1, vt, Et, kt);
}
// @__NO_SIDE_EFFECTS__
function Ft(e) {
	return It(e, !0, _t, Dt, At);
}
function It(e, t, n, r, i) {
	if (!v(e) || e.__v_raw && !(t && e.__v_isReactive) || e.__v_skip || !Object.isExtensible(e)) return e;
	let a = i.get(e);
	if (a) return a;
	let o = Mt(S(e));
	if (o === 0) return e;
	let s = new Proxy(e, o === 2 ? r : n);
	return i.set(e, s), s;
}
// @__NO_SIDE_EFFECTS__
function Lt(e) {
	return /* @__PURE__ */ Rt(e) ? /* @__PURE__ */ Lt(e.__v_raw) : !!(e && e.__v_isReactive);
}
// @__NO_SIDE_EFFECTS__
function Rt(e) {
	return !!(e && e.__v_isReadonly);
}
// @__NO_SIDE_EFFECTS__
function zt(e) {
	return !!(e && e.__v_isShallow);
}
// @__NO_SIDE_EFFECTS__
function Bt(e) {
	return e ? !!e.__v_raw : !1;
}
// @__NO_SIDE_EFFECTS__
function F(e) {
	let t = e && e.__v_raw;
	return t ? /* @__PURE__ */ F(t) : e;
}
function Vt(e) {
	return !u(e, "__v_skip") && Object.isExtensible(e) && j(e, "__v_skip", !0), e;
}
var Ht = (e) => v(e) ? /* @__PURE__ */ Nt(e) : e, Ut = (e) => v(e) ? /* @__PURE__ */ Ft(e) : e;
// @__NO_SIDE_EFFECTS__
function Wt(e) {
	return e ? e.__v_isRef === !0 : !1;
}
// @__NO_SIDE_EFFECTS__
function I(e) {
	return Gt(e, !1);
}
function Gt(e, t) {
	return /* @__PURE__ */ Wt(e) ? e : new Kt(e, t);
}
var Kt = class {
	constructor(e, t) {
		this.dep = new Ke(), this.__v_isRef = !0, this.__v_isShallow = !1, this._rawValue = t ? e : /* @__PURE__ */ F(e), this._value = t ? e : Ht(e), this.__v_isShallow = t;
	}
	get value() {
		return this.dep.track(), this._value;
	}
	set value(e) {
		let t = this._rawValue, n = this.__v_isShallow || /* @__PURE__ */ zt(e) || /* @__PURE__ */ Rt(e);
		e = n ? e : /* @__PURE__ */ F(e), A(e, t) && (this._rawValue = e, this._value = n ? e : Ht(e), this.dep.trigger());
	}
};
function L(e) {
	return /* @__PURE__ */ Wt(e) ? e.value : e;
}
var qt = {
	get: (e, t, n) => t === "__v_raw" ? e : L(Reflect.get(e, t, n)),
	set: (e, t, n, r) => {
		let i = e[t];
		return /* @__PURE__ */ Wt(i) && !/* @__PURE__ */ Wt(n) ? (i.value = n, !0) : Reflect.set(e, t, n, r);
	}
};
function Jt(e) {
	return /* @__PURE__ */ Lt(e) ? e : new Proxy(e, qt);
}
var Yt = class {
	constructor(e, t, n) {
		this.fn = e, this.setter = t, this._value = void 0, this.dep = new Ke(this), this.__v_isRef = !0, this.deps = void 0, this.depsTail = void 0, this.flags = 16, this.globalVersion = We - 1, this.next = void 0, this.effect = this, this.__v_isReadonly = !t, this.isSSR = n;
	}
	notify() {
		if (this.flags |= 16, !(this.flags & 8) && P !== this) return Ae(this, !0), !0;
	}
	get value() {
		let e = this.dep.track();
		return Ie(this), e && (e.version = this.dep.version), this._value;
	}
	set value(e) {
		this.setter && this.setter(e);
	}
};
// @__NO_SIDE_EFFECTS__
function Xt(e, t, n = !1) {
	let r, i;
	return h(e) ? r = e : (r = e.get, i = e.set), new Yt(r, i, n);
}
var Zt = {}, Qt = /* @__PURE__ */ new WeakMap(), $t = void 0;
function en(e, t = !1, n = $t) {
	if (n) {
		let t = Qt.get(n);
		t || Qt.set(n, t = []), t.push(e);
	}
}
function tn(e, n, i = t) {
	let { immediate: a, deep: o, once: s, scheduler: l, augmentJob: u, call: f } = i, p = (e) => o ? e : /* @__PURE__ */ zt(e) || o === !1 || o === 0 ? nn(e, 1) : nn(e), m, g, _, v, y = !1, b = !1;
	if (/* @__PURE__ */ Wt(e) ? (g = () => e.value, y = /* @__PURE__ */ zt(e)) : /* @__PURE__ */ Lt(e) ? (g = () => p(e), y = !0) : d(e) ? (b = !0, y = e.some((e) => /* @__PURE__ */ Lt(e) || /* @__PURE__ */ zt(e)), g = () => e.map((e) => {
		if (/* @__PURE__ */ Wt(e)) return e.value;
		if (/* @__PURE__ */ Lt(e)) return p(e);
		if (h(e)) return f ? f(e, 2) : e();
	})) : g = h(e) ? n ? f ? () => f(e, 2) : e : () => {
		if (_) {
			Ve();
			try {
				_();
			} finally {
				He();
			}
		}
		let t = $t;
		$t = m;
		try {
			return f ? f(e, 3, [v]) : e(v);
		} finally {
			$t = t;
		}
	} : r, n && o) {
		let e = g, t = o === !0 ? Infinity : o;
		g = () => nn(e(), t);
	}
	let x = we(), S = () => {
		m.stop(), x && x.active && c(x.effects, m);
	};
	if (s && n) {
		let e = n;
		n = (...t) => {
			let n = e(...t);
			return S(), n;
		};
	}
	let C = b ? Array(e.length).fill(Zt) : Zt, w = (e) => {
		if (!(!(m.flags & 1) || !m.dirty && !e)) if (n) {
			let t = m.run();
			if (e || o || y || (b ? t.some((e, t) => A(e, C[t])) : A(t, C))) {
				_ && _();
				let e = $t;
				$t = m;
				try {
					let e = [
						t,
						C === Zt ? void 0 : b && C[0] === Zt ? [] : C,
						v
					];
					C = t, f ? f(n, 3, e) : n(...e);
				} finally {
					$t = e;
				}
			}
		} else m.run();
	};
	return u && u(w), m = new Ee(g), m.scheduler = l ? () => l(w, !1) : w, v = (e) => en(e, !1, m), _ = m.onStop = () => {
		let e = Qt.get(m);
		if (e) {
			if (f) f(e, 4);
			else for (let t of e) t();
			Qt.delete(m);
		}
	}, n ? a ? w(!0) : C = m.run() : l ? l(w.bind(null, !0), !0) : m.run(), S.pause = m.pause.bind(m), S.resume = m.resume.bind(m), S.stop = S, S;
}
function nn(e, t = Infinity, n) {
	if (t <= 0 || !v(e) || e.__v_skip || (n ||= /* @__PURE__ */ new Map(), (n.get(e) || 0) >= t)) return e;
	if (n.set(e, t), t--, /* @__PURE__ */ Wt(e)) nn(e.value, t, n);
	else if (d(e)) for (let r = 0; r < e.length; r++) nn(e[r], t, n);
	else if (p(e) || f(e)) e.forEach((e) => {
		nn(e, t, n);
	});
	else if (C(e)) {
		for (let r in e) nn(e[r], t, n);
		for (let r of Object.getOwnPropertySymbols(e)) Object.prototype.propertyIsEnumerable.call(e, r) && nn(e[r], t, n);
	}
	return e;
}
//#endregion
//#region ../../../../../Volumes/TaterSpeed/Taters/microWakeWord-Trainer-Nvidia-Docker/frontend/node_modules/@vue/runtime-core/dist/runtime-core.esm-bundler.js
function rn(e, t, n, r) {
	try {
		return r ? e(...r) : e();
	} catch (e) {
		on(e, t, n);
	}
}
function an(e, t, n, r) {
	if (h(e)) {
		let i = rn(e, t, n, r);
		return i && y(i) && i.catch((e) => {
			on(e, t, n);
		}), i;
	}
	if (d(e)) {
		let i = [];
		for (let a = 0; a < e.length; a++) i.push(an(e[a], t, n, r));
		return i;
	}
}
function on(e, n, r, i = !0) {
	let a = n ? n.vnode : null, { errorHandler: o, throwUnhandledErrorInProduction: s } = n && n.appContext.config || t;
	if (n) {
		let t = n.parent, i = n.proxy, a = `https://vuejs.org/error-reference/#runtime-${r}`;
		for (; t;) {
			let n = t.ec;
			if (n) {
				for (let t = 0; t < n.length; t++) if (n[t](e, i, a) === !1) return;
			}
			t = t.parent;
		}
		if (o) {
			Ve(), rn(o, null, 10, [
				e,
				i,
				a
			]), He();
			return;
		}
	}
	sn(e, r, a, i, s);
}
function sn(e, t, n, r = !0, i = !1) {
	if (i) throw e;
	console.error(e);
}
var cn = [], ln = -1, un = [], dn = null, fn = 0, pn = /* @__PURE__ */ Promise.resolve(), mn = null;
function hn(e) {
	let t = mn || pn;
	return e ? t.then(this ? e.bind(this) : e) : t;
}
function gn(e) {
	let t = ln + 1, n = cn.length;
	for (; t < n;) {
		let r = t + n >>> 1, i = cn[r], a = Sn(i);
		a < e || a === e && i.flags & 2 ? t = r + 1 : n = r;
	}
	return t;
}
function _n(e) {
	if (!(e.flags & 1)) {
		let t = Sn(e), n = cn[cn.length - 1];
		!n || !(e.flags & 2) && t >= Sn(n) ? cn.push(e) : cn.splice(gn(t), 0, e), e.flags |= 1, vn();
	}
}
function vn() {
	mn ||= pn.then(Cn);
}
function yn(e) {
	d(e) ? un.push(...e) : dn && e.id === -1 ? dn.splice(fn + 1, 0, e) : e.flags & 1 || (un.push(e), e.flags |= 1), vn();
}
function bn(e, t, n = ln + 1) {
	for (; n < cn.length; n++) {
		let t = cn[n];
		if (t && t.flags & 2) {
			if (e && t.id !== e.uid) continue;
			cn.splice(n, 1), n--, t.flags & 4 && (t.flags &= -2), t(), t.flags & 4 || (t.flags &= -2);
		}
	}
}
function xn(e) {
	if (un.length) {
		let e = [...new Set(un)].sort((e, t) => Sn(e) - Sn(t));
		if (un.length = 0, dn) {
			dn.push(...e);
			return;
		}
		for (dn = e, fn = 0; fn < dn.length; fn++) {
			let e = dn[fn];
			e.flags & 4 && (e.flags &= -2), e.flags & 8 || e(), e.flags &= -2;
		}
		dn = null, fn = 0;
	}
}
var Sn = (e) => e.id == null ? e.flags & 2 ? -1 : Infinity : e.id;
function Cn(e) {
	try {
		for (ln = 0; ln < cn.length; ln++) {
			let e = cn[ln];
			e && !(e.flags & 8) && (e.flags & 4 && (e.flags &= -2), rn(e, e.i, e.i ? 15 : 14), e.flags & 4 || (e.flags &= -2));
		}
	} finally {
		for (; ln < cn.length; ln++) {
			let e = cn[ln];
			e && (e.flags &= -2);
		}
		ln = -1, cn.length = 0, xn(e), mn = null, (cn.length || un.length) && Cn(e);
	}
}
var wn = null, Tn = null;
function En(e) {
	let t = wn;
	return wn = e, Tn = e && e.type.__scopeId || null, t;
}
function Dn(e, t = wn, n) {
	if (!t || e._n) return e;
	let r = (...n) => {
		r._d && ra(-1);
		let i = En(t), a = $i.length, o;
		try {
			o = e(...n);
		} finally {
			for (let e = $i.length; e > a; e--) ta();
			En(i), r._d && ra(1);
		}
		return o;
	};
	return r._n = !0, r._c = !0, r._d = !0, r;
}
function R(e, n) {
	if (wn === null) return e;
	let r = Ra(wn), i = e.dirs ||= [];
	for (let e = 0; e < n.length; e++) {
		let [a, o, s, c = t] = n[e];
		a && (h(a) && (a = {
			mounted: a,
			updated: a
		}), a.deep && nn(o), i.push({
			dir: a,
			instance: r,
			value: o,
			oldValue: void 0,
			arg: s,
			modifiers: c
		}));
	}
	return e;
}
function On(e, t, n, r) {
	let i = e.dirs, a = t && t.dirs;
	for (let o = 0; o < i.length; o++) {
		let s = i[o];
		a && (s.oldValue = a[o].value);
		let c = s.dir[r];
		c && (Ve(), an(c, n, 8, [
			e.el,
			s,
			e,
			t
		]), He());
	}
}
function kn(e, t) {
	if (Sa) {
		let n = Sa.provides, r = Sa.parent && Sa.parent.provides;
		r === n && (n = Sa.provides = Object.create(r)), n[e] = t;
	}
}
function An(e, t, n = !1) {
	let r = Ca();
	if (r || oi) {
		let i = oi ? oi._context.provides : r ? r.parent == null || r.ce ? r.vnode.appContext && r.vnode.appContext.provides : r.parent.provides : void 0;
		if (i && e in i) return i[e];
		if (arguments.length > 1) return n && h(t) ? t.call(r && r.proxy) : t;
	}
}
var jn = /* @__PURE__ */ Symbol.for("v-scx"), Mn = () => An(jn);
function Nn(e, t, n) {
	return Pn(e, t, n);
}
function Pn(e, n, i = t) {
	let { immediate: a, deep: o, flush: c, once: l } = i, u = s({}, i), d = n && a || !n && c !== "post", f;
	if (ka) {
		if (c === "sync") {
			let e = Mn();
			f = e.__watcherHandles ||= [];
		} else if (!d) {
			let e = () => {};
			return e.stop = r, e.resume = r, e.pause = r, e;
		}
	}
	let p = Sa;
	u.call = (e, t, n) => an(e, p, t, n);
	let m = !1;
	c === "post" ? u.scheduler = (e) => {
		Li(e, p && p.suspense);
	} : c !== "sync" && (m = !0, u.scheduler = (e, t) => {
		t ? e() : _n(e);
	}), u.augmentJob = (e) => {
		n && (e.flags |= 4), m && (e.flags |= 2, p && (e.id = p.uid, e.i = p));
	};
	let h = tn(e, n, u);
	return ka && (f ? f.push(h) : d && h()), h;
}
function Fn(e, t, n) {
	let r = this.proxy, i = g(e) ? e.includes(".") ? In(r, e) : () => r[e] : e.bind(r, r), a;
	h(t) ? a = t : (a = t.handler, n = t);
	let o = Ea(this), s = Pn(i, a.bind(r), n);
	return o(), s;
}
function In(e, t) {
	let n = t.split(".");
	return () => {
		let t = e;
		for (let e = 0; e < n.length && t; e++) t = t[n[e]];
		return t;
	};
}
var Ln = /* @__PURE__ */ new WeakMap(), Rn = /* @__PURE__ */ Symbol("_vte"), zn = (e) => e.__isTeleport, Bn = (e) => e && (e.disabled || e.disabled === ""), Vn = (e) => e && (e.defer || e.defer === ""), Hn = (e) => typeof SVGElement < "u" && e instanceof SVGElement, Un = (e) => typeof MathMLElement == "function" && e instanceof MathMLElement, Wn = (e, t) => {
	let n = e && e.to;
	return g(n) ? t ? t(n) : null : n;
}, Gn = {
	name: "Teleport",
	__isTeleport: !0,
	process(e, t, n, r, i, a, o, s, c, l) {
		let { mc: u, pc: d, pbc: f, o: { insert: p, querySelector: m, createText: h, createComment: g, parentNode: _ } } = l, v = Bn(t.props), { dynamicChildren: y } = t, b = (e, t, n) => {
			e.shapeFlag & 16 && u(e.children, t, n, i, a, o, s, c);
		}, x = (e = t) => {
			let n = Bn(e.props), r = e.target = Wn(e.props, m), a = Xn(r, e, h, p);
			r && (o !== "svg" && Hn(r) ? o = "svg" : o !== "mathml" && Un(r) && (o = "mathml"), i && i.isCE && (i.ce._teleportTargets || (i.ce._teleportTargets = /* @__PURE__ */ new Set())).add(r), n || (b(e, r, a), Yn(e, !1)));
		}, S = (e) => {
			let t = () => {
				if (Ln.get(e) === t) {
					if (Ln.delete(e), Bn(e.props)) {
						let t = _(e.el) || n;
						b(e, t, e.anchor), Yn(e, !0);
					}
					x(e);
				}
			};
			Ln.set(e, t), Li(t, a);
		};
		if (e == null) {
			let e = t.el = h(""), i = t.anchor = h("");
			if (p(e, n, r), p(i, n, r), Vn(t.props) || a && a.pendingBranch) {
				S(t);
				return;
			}
			v && (b(t, n, i), Yn(t, !0)), x();
		} else {
			t.el = e.el;
			let r = t.anchor = e.anchor, u = Ln.get(e);
			if (u) {
				u.flags |= 8, Ln.delete(e), S(t);
				return;
			}
			t.targetStart = e.targetStart;
			let p = t.target = e.target, h = t.targetAnchor = e.targetAnchor, g = Bn(e.props), _ = g ? n : p, b = g ? r : h;
			if (o === "svg" || Hn(p) ? o = "svg" : (o === "mathml" || Un(p)) && (o = "mathml"), y ? (f(e.dynamicChildren, y, _, i, a, o, s), Ui(e, t, !0)) : c || d(e, t, _, b, i, a, o, s, !1), v) g ? t.props && e.props && t.props.to !== e.props.to && (t.props.to = e.props.to) : Kn(t, n, r, l, 1);
			else if ((t.props && t.props.to) !== (e.props && e.props.to)) {
				let e = Wn(t.props, m);
				e && (t.target = e, Kn(t, e, null, l, 0));
			} else g && Kn(t, p, h, l, 1);
			Yn(t, v);
		}
	},
	remove(e, t, n, { um: r, o: { remove: i } }, a) {
		let { shapeFlag: o, children: s, anchor: c, targetStart: l, targetAnchor: u, target: d, props: f } = e, p = Bn(f), m = a || !p, h = Ln.get(e);
		if (h && (h.flags |= 8, Ln.delete(e)), d && (i(l), i(u)), a && i(c), !h && (p || d) && o & 16) for (let e = 0; e < s.length; e++) {
			let i = s[e];
			r(i, t, n, m, !!i.dynamicChildren);
		}
	},
	move: Kn,
	hydrate: qn
};
function Kn(e, t, n, { o: { insert: r }, m: i }, a = 2) {
	a === 0 && r(e.targetAnchor, t, n);
	let { el: o, anchor: s, shapeFlag: c, children: l, props: u } = e, d = a === 2;
	if (d && r(o, t, n), !Ln.has(e) && (!d || Bn(u)) && c & 16) for (let e = 0; e < l.length; e++) i(l[e], t, n, 2);
	d && r(s, t, n);
}
function qn(e, t, n, r, i, a, { o: { nextSibling: o, parentNode: s, querySelector: c, insert: l, createText: u } }, d) {
	function f(e, n) {
		let r = n;
		for (; r;) {
			if (r && r.nodeType === 8) {
				if (r.data === "teleport start anchor") t.targetStart = r;
				else if (r.data === "teleport anchor") {
					t.targetAnchor = r, e._lpa = t.targetAnchor && o(t.targetAnchor);
					break;
				}
			}
			r = o(r);
		}
	}
	function p(e, t) {
		t.anchor = d(o(e), t, s(e), n, r, i, a);
	}
	let m = t.target = Wn(t.props, c), h = Bn(t.props);
	if (m) {
		let c = m._lpa || m.firstChild;
		t.shapeFlag & 16 && (h ? (p(e, t), f(m, c), t.targetAnchor || Xn(m, t, u, l, s(e) === m ? e : null)) : (t.anchor = o(e), f(m, c), t.targetAnchor || Xn(m, t, u, l), d(c && o(c), t, m, n, r, i, a))), Yn(t, h);
	} else h && t.shapeFlag & 16 && (p(e, t), t.targetStart = e, t.targetAnchor = o(e));
	return t.anchor && o(t.anchor);
}
var Jn = Gn;
function Yn(e, t) {
	let n = e.ctx;
	if (n && n.ut) {
		let r, i;
		for (t ? (r = e.el, i = e.anchor) : (r = e.targetStart, i = e.targetAnchor); r && r !== i;) r.nodeType === 1 && r.setAttribute("data-v-owner", n.uid), r = r.nextSibling;
		n.ut();
	}
}
function Xn(e, t, n, r, i = null) {
	let a = t.targetStart = n(""), o = t.targetAnchor = n("");
	return a[Rn] = o, e && (r(a, e, i), r(o, e, i)), o;
}
var Zn = /* @__PURE__ */ Symbol("_leaveCb"), Qn = /* @__PURE__ */ Symbol("_enterCb");
function $n() {
	let e = {
		isMounted: !1,
		isLeaving: !1,
		isUnmounting: !1,
		leavingVNodes: /* @__PURE__ */ new Map()
	};
	return Dr(() => {
		e.isMounted = !0;
	}), Ar(() => {
		e.isUnmounting = !0;
	}), e;
}
var er = [Function, Array], tr = {
	mode: String,
	appear: Boolean,
	persisted: Boolean,
	onBeforeEnter: er,
	onEnter: er,
	onAfterEnter: er,
	onEnterCancelled: er,
	onBeforeLeave: er,
	onLeave: er,
	onAfterLeave: er,
	onLeaveCancelled: er,
	onBeforeAppear: er,
	onAppear: er,
	onAfterAppear: er,
	onAppearCancelled: er
}, nr = (e) => {
	let t = e.subTree;
	return t.component ? nr(t.component) : t;
}, rr = {
	name: "BaseTransition",
	props: tr,
	setup(e, { slots: t }) {
		let n = Ca(), r = $n();
		return () => {
			let i = t.default && dr(t.default(), !0), a = i && i.length ? ir(i) : n.subTree ? K() : void 0;
			if (!a) return;
			let o = /* @__PURE__ */ F(e), { mode: s } = o;
			if (r.isLeaving) return cr(a);
			let c = lr(a);
			if (!c) return cr(a);
			let l = sr(c, o, r, n, (e) => l = e);
			c.type !== Zi && ur(c, l);
			let u = n.subTree && lr(n.subTree);
			if (u && u.type !== Zi && !sa(u, c) && nr(n).type !== Zi) {
				let e = sr(u, o, r, n);
				if (ur(u, e), s === "out-in" && c.type !== Zi) return r.isLeaving = !0, e.afterLeave = () => {
					r.isLeaving = !1, n.job.flags & 8 || n.update(), delete e.afterLeave, u = void 0;
				}, cr(a);
				s === "in-out" && c.type !== Zi ? e.delayLeave = (e, t, n) => {
					let i = or(r, u);
					i[String(u.key)] = u, e[Zn] = () => {
						t(), e[Zn] = void 0, delete l.delayedLeave, u = void 0;
					}, l.delayedLeave = () => {
						n(), delete l.delayedLeave, u = void 0;
					};
				} : u = void 0;
			} else u &&= void 0;
			return a;
		};
	}
};
function ir(e) {
	let t = e[0];
	if (e.length > 1) {
		for (let n of e) if (n.type !== Zi) {
			t = n;
			break;
		}
	}
	return t;
}
var ar = rr;
function or(e, t) {
	let { leavingVNodes: n } = e, r = n.get(t.type);
	return r || (r = /* @__PURE__ */ Object.create(null), n.set(t.type, r)), r;
}
function sr(e, t, n, r, i) {
	let { appear: a, mode: o, persisted: s = !1, onBeforeEnter: c, onEnter: l, onAfterEnter: u, onEnterCancelled: f, onBeforeLeave: p, onLeave: m, onAfterLeave: h, onLeaveCancelled: g, onBeforeAppear: _, onAppear: v, onAfterAppear: y, onAppearCancelled: b } = t, x = String(e.key), S = or(n, e), C = (e, t) => {
		e && an(e, r, 9, t);
	}, w = (e, t) => {
		let n = t[1];
		C(e, t), d(e) ? e.every((e) => e.length <= 1) && n() : e.length <= 1 && n();
	}, ee = {
		mode: o,
		persisted: s,
		beforeEnter(t) {
			let r = c;
			if (!n.isMounted) if (a) r = _ || c;
			else return;
			t[Zn] && t[Zn](!0);
			let i = S[x];
			i && sa(e, i) && i.el[Zn] && i.el[Zn](), C(r, [t]);
		},
		enter(t) {
			if (S[x] === e) return;
			let r = l, i = u, o = f;
			if (!n.isMounted) if (a) r = v || l, i = y || u, o = b || f;
			else return;
			let s = !1;
			t[Qn] = (e) => {
				s || (s = !0, C(e ? o : i, [t]), ee.delayedLeave && ee.delayedLeave(), t[Qn] = void 0);
			};
			let c = t[Qn].bind(null, !1);
			r ? w(r, [t, c]) : c();
		},
		leave(t, r) {
			let i = String(e.key);
			if (t[Qn] && t[Qn](!0), n.isUnmounting) return r();
			C(p, [t]);
			let a = !1;
			t[Zn] = (n) => {
				a || (a = !0, r(), C(n ? g : h, [t]), t[Zn] = void 0, S[i] === e && delete S[i]);
			};
			let o = t[Zn].bind(null, !1);
			S[i] = e, m ? w(m, [t, o]) : o();
		},
		clone(e) {
			let a = sr(e, t, n, r, i);
			return i && i(a), a;
		}
	};
	return ee;
}
function cr(e) {
	if (yr(e)) return e = fa(e), e.children = null, e;
}
function lr(e) {
	if (!yr(e)) return zn(e.type) && e.children ? ir(e.children) : e;
	if (e.component) return e.component.subTree;
	let { shapeFlag: t, children: n } = e;
	if (n) {
		if (t & 16) return n[0];
		if (t & 32 && h(n.default)) return n.default();
	}
}
function ur(e, t) {
	e.shapeFlag & 6 && e.component ? (e.transition = t, ur(e.component.subTree, t)) : e.shapeFlag & 128 ? (e.ssContent.transition = t.clone(e.ssContent), e.ssFallback.transition = t.clone(e.ssFallback)) : e.transition = t;
}
function dr(e, t = !1, n) {
	let r = [], i = 0;
	for (let a = 0; a < e.length; a++) {
		let o = e[a], s = n == null ? o.key : String(n) + String(o.key == null ? a : o.key);
		o.type === B ? (o.patchFlag & 128 && i++, r = r.concat(dr(o.children, t, s))) : (t || o.type !== Zi) && r.push(s == null ? o : fa(o, { key: s }));
	}
	if (i > 1) for (let e = 0; e < r.length; e++) r[e].patchFlag = -2;
	return r;
}
// @__NO_SIDE_EFFECTS__
function fr(e, t) {
	return h(e) ? /* @__PURE__ */ s({ name: e.name }, t, { setup: e }) : e;
}
function pr(e) {
	e.ids = [
		e.ids[0] + e.ids[2]++ + "-",
		0,
		0
	];
}
function mr(e, t) {
	let n;
	return !!((n = Object.getOwnPropertyDescriptor(e, t)) && !n.configurable);
}
var hr = /* @__PURE__ */ new WeakMap();
function gr(e, n, r, a, o = !1) {
	if (d(e)) {
		e.forEach((e, t) => gr(e, n && (d(n) ? n[t] : n), r, a, o));
		return;
	}
	if (vr(a) && !o) {
		a.shapeFlag & 512 && a.type.__asyncResolved && a.component.subTree.component && gr(e, n, r, a.component.subTree);
		return;
	}
	let s = a.shapeFlag & 4 ? Ra(a.component) : a.el, l = o ? null : s, { i: f, r: p } = e, m = n && n.r, _ = f.refs === t ? f.refs = {} : f.refs, v = f.setupState, y = /* @__PURE__ */ F(v), b = v === t ? i : (e) => !mr(_, e) && u(y, e), x = (e, t) => !(t && mr(_, t));
	if (m != null && m !== p) {
		if (_r(n), g(m)) _[m] = null, b(m) && (v[m] = null);
		else if (/* @__PURE__ */ Wt(m)) {
			let e = n;
			x(m, e.k) && (m.value = null), e.k && (_[e.k] = null);
		}
	}
	if (h(p)) rn(p, f, 12, [l, _]);
	else {
		let t = g(p), n = /* @__PURE__ */ Wt(p);
		if (t || n) {
			let i = () => {
				if (e.f) {
					let n = t ? b(p) ? v[p] : _[p] : x(p) || !e.k ? p.value : _[e.k];
					if (o) d(n) && c(n, s);
					else if (d(n)) n.includes(s) || n.push(s);
					else if (t) _[p] = [s], b(p) && (v[p] = _[p]);
					else {
						let t = [s];
						x(p, e.k) && (p.value = t), e.k && (_[e.k] = t);
					}
				} else t ? (_[p] = l, b(p) && (v[p] = l)) : n && (x(p, e.k) && (p.value = l), e.k && (_[e.k] = l));
			};
			if (l) {
				let t = () => {
					i(), hr.delete(e);
				};
				t.id = -1, hr.set(e, t), Li(t, r);
			} else _r(e), i();
		}
	}
}
function _r(e) {
	let t = hr.get(e);
	t && (t.flags |= 8, hr.delete(e));
}
se().requestIdleCallback, se().cancelIdleCallback;
var vr = (e) => !!e.type.__asyncLoader, yr = (e) => e.type.__isKeepAlive;
function br(e, t) {
	Sr(e, "a", t);
}
function xr(e, t) {
	Sr(e, "da", t);
}
function Sr(e, t, n = Sa) {
	let r = e.__wdc ||= () => {
		let t = n;
		for (; t;) {
			if (t.isDeactivated) return;
			t = t.parent;
		}
		return e();
	};
	if (wr(t, r, n), n) {
		let e = n.parent;
		for (; e && e.parent;) yr(e.parent.vnode) && Cr(r, t, n, e), e = e.parent;
	}
}
function Cr(e, t, n, r) {
	let i = wr(t, e, r, !0);
	jr(() => {
		c(r[t], i);
	}, n);
}
function wr(e, t, n = Sa, r = !1) {
	if (n) {
		let i = n[e] || (n[e] = []), a = t.__weh ||= (...r) => {
			Ve();
			let i = Ea(n), a = an(t, n, e, r);
			return i(), He(), a;
		};
		return r ? i.unshift(a) : i.push(a), a;
	}
}
var Tr = (e) => (t, n = Sa) => {
	(!ka || e === "sp") && wr(e, (...e) => t(...e), n);
}, Er = Tr("bm"), Dr = Tr("m"), Or = Tr("bu"), kr = Tr("u"), Ar = Tr("bum"), jr = Tr("um"), Mr = Tr("sp"), Nr = Tr("rtg"), Pr = Tr("rtc");
function Fr(e, t = Sa) {
	wr("ec", e, t);
}
var Ir = /* @__PURE__ */ Symbol.for("v-ndc");
function z(e, t, n, r) {
	let i, a = n && n[r], o = d(e);
	if (o || g(e)) {
		let n = o && /* @__PURE__ */ Lt(e), r = !1, s = !1;
		n && (r = !/* @__PURE__ */ zt(e), s = /* @__PURE__ */ Rt(e), e = tt(e)), i = Array(e.length);
		for (let n = 0, o = e.length; n < o; n++) i[n] = t(r ? s ? Ut(Ht(e[n])) : Ht(e[n]) : e[n], n, void 0, a && a[n]);
	} else if (typeof e == "number") {
		i = Array(e);
		for (let n = 0; n < e; n++) i[n] = t(n + 1, n, void 0, a && a[n]);
	} else if (v(e)) if (e[Symbol.iterator]) i = Array.from(e, (e, n) => t(e, n, void 0, a && a[n]));
	else {
		let n = Object.keys(e);
		i = Array(n.length);
		for (let r = 0, o = n.length; r < o; r++) {
			let o = n[r];
			i[r] = t(e[o], o, r, a && a[r]);
		}
	}
	else i = [];
	return n && (n[r] = i), i;
}
var Lr = (e) => e ? Oa(e) ? Ra(e) : Lr(e.parent) : null, Rr = /* @__PURE__ */ s(/* @__PURE__ */ Object.create(null), {
	$: (e) => e,
	$el: (e) => e.vnode.el,
	$data: (e) => e.data,
	$props: (e) => e.props,
	$attrs: (e) => e.attrs,
	$slots: (e) => e.slots,
	$refs: (e) => e.refs,
	$parent: (e) => Lr(e.parent),
	$root: (e) => Lr(e.root),
	$host: (e) => e.ce,
	$emit: (e) => e.emit,
	$options: (e) => qr(e),
	$forceUpdate: (e) => e.f ||= () => {
		_n(e.update);
	},
	$nextTick: (e) => e.n ||= hn.bind(e.proxy),
	$watch: (e) => Fn.bind(e)
}), zr = (e, n) => e !== t && !e.__isScriptSetup && u(e, n), Br = {
	get({ _: e }, n) {
		if (n === "__v_skip") return !0;
		let { ctx: r, setupState: i, data: a, props: o, accessCache: s, type: c, appContext: l } = e;
		if (n[0] !== "$") {
			let e = s[n];
			if (e !== void 0) switch (e) {
				case 1: return i[n];
				case 2: return a[n];
				case 4: return r[n];
				case 3: return o[n];
			}
			else if (zr(i, n)) return s[n] = 1, i[n];
			else if (a !== t && u(a, n)) return s[n] = 2, a[n];
			else if (u(o, n)) return s[n] = 3, o[n];
			else if (r !== t && u(r, n)) return s[n] = 4, r[n];
			else Hr && (s[n] = 0);
		}
		let d = Rr[n], f, p;
		if (d) return n === "$attrs" && Qe(e.attrs, "get", ""), d(e);
		if ((f = c.__cssModules) && (f = f[n])) return f;
		if (r !== t && u(r, n)) return s[n] = 4, r[n];
		if (p = l.config.globalProperties, u(p, n)) return p[n];
	},
	set({ _: e }, n, r) {
		let { data: i, setupState: a, ctx: o } = e;
		return zr(a, n) ? (a[n] = r, !0) : i !== t && u(i, n) ? (i[n] = r, !0) : u(e.props, n) || n[0] === "$" && n.slice(1) in e ? !1 : (o[n] = r, !0);
	},
	has({ _: { data: e, setupState: n, accessCache: r, ctx: i, appContext: a, props: o, type: s } }, c) {
		let l;
		return !!(r[c] || e !== t && c[0] !== "$" && u(e, c) || zr(n, c) || u(o, c) || u(i, c) || u(Rr, c) || u(a.config.globalProperties, c) || (l = s.__cssModules) && l[c]);
	},
	defineProperty(e, t, n) {
		return n.get == null ? u(n, "value") && this.set(e, t, n.value, null) : e._.accessCache[t] = 0, Reflect.defineProperty(e, t, n);
	}
};
function Vr(e) {
	return d(e) ? e.reduce((e, t) => (e[t] = null, e), {}) : e;
}
var Hr = !0;
function Ur(e) {
	let t = qr(e), n = e.proxy, i = e.ctx;
	Hr = !1, t.beforeCreate && Gr(t.beforeCreate, e, "bc");
	let { data: a, computed: o, methods: s, watch: c, provide: l, inject: u, created: f, beforeMount: p, mounted: m, beforeUpdate: g, updated: _, activated: y, deactivated: b, beforeDestroy: x, beforeUnmount: S, destroyed: C, unmounted: w, render: ee, renderTracked: T, renderTriggered: E, errorCaptured: D, serverPrefetch: te, expose: O, inheritAttrs: ne, components: k, directives: A, filters: re } = t;
	if (u && Wr(u, i, null), s) for (let e in s) {
		let t = s[e];
		h(t) && (i[e] = t.bind(n));
	}
	if (a) {
		let t = a.call(n, n);
		v(t) && (e.data = /* @__PURE__ */ Nt(t));
	}
	if (Hr = !0, o) for (let e in o) {
		let t = o[e], a = q({
			get: h(t) ? t.bind(n, n) : h(t.get) ? t.get.bind(n, n) : r,
			set: !h(t) && h(t.set) ? t.set.bind(n) : r
		});
		Object.defineProperty(i, e, {
			enumerable: !0,
			configurable: !0,
			get: () => a.value,
			set: (e) => a.value = e
		});
	}
	if (c) for (let e in c) Kr(c[e], i, n, e);
	if (l) {
		let e = h(l) ? l.call(n) : l;
		Reflect.ownKeys(e).forEach((t) => {
			kn(t, e[t]);
		});
	}
	f && Gr(f, e, "c");
	function j(e, t) {
		d(t) ? t.forEach((t) => e(t.bind(n))) : t && e(t.bind(n));
	}
	if (j(Er, p), j(Dr, m), j(Or, g), j(kr, _), j(br, y), j(xr, b), j(Fr, D), j(Pr, T), j(Nr, E), j(Ar, S), j(jr, w), j(Mr, te), d(O)) if (O.length) {
		let t = e.exposed ||= {};
		O.forEach((e) => {
			Object.defineProperty(t, e, {
				get: () => n[e],
				set: (t) => n[e] = t,
				enumerable: !0
			});
		});
	} else e.exposed ||= {};
	ee && e.render === r && (e.render = ee), ne != null && (e.inheritAttrs = ne), k && (e.components = k), A && (e.directives = A), te && pr(e);
}
function Wr(e, t, n = r) {
	d(e) && (e = Qr(e));
	for (let n in e) {
		let r = e[n], i;
		i = v(r) ? "default" in r ? An(r.from || n, r.default, !0) : An(r.from || n) : An(r), /* @__PURE__ */ Wt(i) ? Object.defineProperty(t, n, {
			enumerable: !0,
			configurable: !0,
			get: () => i.value,
			set: (e) => i.value = e
		}) : t[n] = i;
	}
}
function Gr(e, t, n) {
	an(d(e) ? e.map((e) => e.bind(t.proxy)) : e.bind(t.proxy), t, n);
}
function Kr(e, t, n, r) {
	let i = r.includes(".") ? In(n, r) : () => n[r];
	if (g(e)) {
		let n = t[e];
		h(n) && Nn(i, n);
	} else if (h(e)) Nn(i, e.bind(n));
	else if (v(e)) if (d(e)) e.forEach((e) => Kr(e, t, n, r));
	else {
		let r = h(e.handler) ? e.handler.bind(n) : t[e.handler];
		h(r) && Nn(i, r, e);
	}
}
function qr(e) {
	let t = e.type, { mixins: n, extends: r } = t, { mixins: i, optionsCache: a, config: { optionMergeStrategies: o } } = e.appContext, s = a.get(t), c;
	return s ? c = s : !i.length && !n && !r ? c = t : (c = {}, i.length && i.forEach((e) => Jr(c, e, o, !0)), Jr(c, t, o)), v(t) && a.set(t, c), c;
}
function Jr(e, t, n, r = !1) {
	let { mixins: i, extends: a } = t;
	a && Jr(e, a, n, !0), i && i.forEach((t) => Jr(e, t, n, !0));
	for (let i in t) if (!(r && i === "expose")) {
		let r = Yr[i] || n && n[i];
		e[i] = r ? r(e[i], t[i]) : t[i];
	}
	return e;
}
var Yr = {
	data: Xr,
	props: ti,
	emits: ti,
	methods: ei,
	computed: ei,
	beforeCreate: $r,
	created: $r,
	beforeMount: $r,
	mounted: $r,
	beforeUpdate: $r,
	updated: $r,
	beforeDestroy: $r,
	beforeUnmount: $r,
	destroyed: $r,
	unmounted: $r,
	activated: $r,
	deactivated: $r,
	errorCaptured: $r,
	serverPrefetch: $r,
	components: ei,
	directives: ei,
	watch: ni,
	provide: Xr,
	inject: Zr
};
function Xr(e, t) {
	return t ? e ? function() {
		return s(h(e) ? e.call(this, this) : e, h(t) ? t.call(this, this) : t);
	} : t : e;
}
function Zr(e, t) {
	return ei(Qr(e), Qr(t));
}
function Qr(e) {
	if (d(e)) {
		let t = {};
		for (let n = 0; n < e.length; n++) t[e[n]] = e[n];
		return t;
	}
	return e;
}
function $r(e, t) {
	return e ? [...new Set([].concat(e, t))] : t;
}
function ei(e, t) {
	return e ? s(/* @__PURE__ */ Object.create(null), e, t) : t;
}
function ti(e, t) {
	return e ? d(e) && d(t) ? [.../* @__PURE__ */ new Set([...e, ...t])] : s(/* @__PURE__ */ Object.create(null), Vr(e), Vr(t ?? {})) : t;
}
function ni(e, t) {
	if (!e) return t;
	if (!t) return e;
	let n = s(/* @__PURE__ */ Object.create(null), e);
	for (let r in t) n[r] = $r(e[r], t[r]);
	return n;
}
function ri() {
	return {
		app: null,
		config: {
			isNativeTag: i,
			performance: !1,
			globalProperties: {},
			optionMergeStrategies: {},
			errorHandler: void 0,
			warnHandler: void 0,
			compilerOptions: {}
		},
		mixins: [],
		components: {},
		directives: {},
		provides: /* @__PURE__ */ Object.create(null),
		optionsCache: /* @__PURE__ */ new WeakMap(),
		propsCache: /* @__PURE__ */ new WeakMap(),
		emitsCache: /* @__PURE__ */ new WeakMap()
	};
}
var ii = 0;
function ai(e, t) {
	return function(n, r = null) {
		h(n) || (n = s({}, n)), r != null && !v(r) && (r = null);
		let i = ri(), a = /* @__PURE__ */ new WeakSet(), o = [], c = !1, l = i.app = {
			_uid: ii++,
			_component: n,
			_props: r,
			_container: null,
			_context: i,
			_instance: null,
			version: Va,
			get config() {
				return i.config;
			},
			set config(e) {},
			use(e, ...t) {
				return a.has(e) || (e && h(e.install) ? (a.add(e), e.install(l, ...t)) : h(e) && (a.add(e), e(l, ...t))), l;
			},
			mixin(e) {
				return i.mixins.includes(e) || i.mixins.push(e), l;
			},
			component(e, t) {
				return t ? (i.components[e] = t, l) : i.components[e];
			},
			directive(e, t) {
				return t ? (i.directives[e] = t, l) : i.directives[e];
			},
			mount(a, o, s) {
				if (!c) {
					let u = l._ceVNode || W(n, r);
					return u.appContext = i, s === !0 ? s = "svg" : s === !1 && (s = void 0), o && t ? t(u, a) : e(u, a, s), c = !0, l._container = a, a.__vue_app__ = l, Ra(u.component);
				}
			},
			onUnmount(e) {
				o.push(e);
			},
			unmount() {
				c && (an(o, l._instance, 16), e(null, l._container), delete l._container.__vue_app__);
			},
			provide(e, t) {
				return i.provides[e] = t, l;
			},
			runWithContext(e) {
				let t = oi;
				oi = l;
				try {
					return e();
				} finally {
					oi = t;
				}
			}
		};
		return l;
	};
}
var oi = null, si = (e, t) => t === "modelValue" || t === "model-value" ? e.modelModifiers : e[`${t}Modifiers`] || e[`${D(t)}Modifiers`] || e[`${O(t)}Modifiers`];
function ci(e, n, ...r) {
	if (e.isUnmounted) return;
	let i = e.vnode.props || t, a = r, o = n.startsWith("update:"), s = o && si(i, n.slice(7));
	s && (s.trim && (a = r.map((e) => g(e) ? e.trim() : e)), s.number && (a = r.map(ie)));
	let c, l = i[c = k(n)] || i[c = k(D(n))];
	!l && o && (l = i[c = k(O(n))]), l && an(l, e, 6, a);
	let u = i[c + "Once"];
	if (u) {
		if (!e.emitted) e.emitted = {};
		else if (e.emitted[c]) return;
		e.emitted[c] = !0, an(u, e, 6, a);
	}
}
var li = /* @__PURE__ */ new WeakMap();
function ui(e, t, n = !1) {
	let r = n ? li : t.emitsCache, i = r.get(e);
	if (i !== void 0) return i;
	let a = e.emits, o = {}, c = !1;
	if (!h(e)) {
		let r = (e) => {
			let n = ui(e, t, !0);
			n && (c = !0, s(o, n));
		};
		!n && t.mixins.length && t.mixins.forEach(r), e.extends && r(e.extends), e.mixins && e.mixins.forEach(r);
	}
	return !a && !c ? (v(e) && r.set(e, null), null) : (d(a) ? a.forEach((e) => o[e] = null) : s(o, a), v(e) && r.set(e, o), o);
}
function di(e, t) {
	return !e || !a(t) ? !1 : (t = t.slice(2), t = t === "Once" ? t : t.replace(/Once$/, ""), u(e, t[0].toLowerCase() + t.slice(1)) || u(e, O(t)) || u(e, t));
}
function fi(e) {
	let { type: t, vnode: n, proxy: r, withProxy: i, propsOptions: [a], slots: s, attrs: c, emit: l, render: u, renderCache: d, props: f, data: p, setupState: m, ctx: h, inheritAttrs: g } = e, _ = En(e), v, y;
	try {
		if (n.shapeFlag & 4) {
			let e = i || r, t = e;
			v = ma(u.call(t, e, d, f, m, p, h)), y = c;
		} else {
			let e = t;
			v = ma(e.length > 1 ? e(f, {
				attrs: c,
				slots: s,
				emit: l
			}) : e(f, null)), y = t.props ? c : pi(c);
		}
	} catch (t) {
		$i.length = 0, on(t, e, 1), v = W(Zi);
	}
	let b = v;
	if (y && g !== !1) {
		let e = Object.keys(y), { shapeFlag: t } = b;
		e.length && t & 7 && (a && e.some(o) && (y = mi(y, a)), b = fa(b, y, !1, !0));
	}
	return n.dirs && (b = fa(b, null, !1, !0), b.dirs = b.dirs ? b.dirs.concat(n.dirs) : n.dirs), n.transition && ur(b, n.transition), v = b, En(_), v;
}
var pi = (e) => {
	let t;
	for (let n in e) (n === "class" || n === "style" || a(n)) && ((t ||= {})[n] = e[n]);
	return t;
}, mi = (e, t) => {
	let n = {};
	for (let r in e) (!o(r) || !(r.slice(9) in t)) && (n[r] = e[r]);
	return n;
};
function hi(e, t, n) {
	let { props: r, children: i, component: a } = e, { props: o, children: s, patchFlag: c } = t, l = a.emitsOptions;
	if (t.dirs || t.transition) return !0;
	if (n && c >= 0) {
		if (c & 1024) return !0;
		if (c & 16) return r ? gi(r, o, l) : !!o;
		if (c & 8) {
			let e = t.dynamicProps;
			for (let t = 0; t < e.length; t++) {
				let n = e[t];
				if (_i(o, r, n) && !di(l, n)) return !0;
			}
		}
	} else return (i || s) && (!s || !s.$stable) ? !0 : r === o ? !1 : r ? !o || gi(r, o, l) : !!o;
	return !1;
}
function gi(e, t, n) {
	let r = Object.keys(t);
	if (r.length !== Object.keys(e).length) return !0;
	for (let i = 0; i < r.length; i++) {
		let a = r[i];
		if (_i(t, e, a) && !di(n, a)) return !0;
	}
	return !1;
}
function _i(e, t, n) {
	let r = e[n], i = t[n];
	return n === "style" && v(r) && v(i) ? !_e(r, i) : r !== i;
}
function vi({ vnode: e, parent: t, suspense: n }, r) {
	for (; t;) {
		let n = t.subTree;
		if (n.suspense && n.suspense.activeBranch === e && (n.suspense.vnode.el = n.el = r, e = n), n === e) (e = t.vnode).el = r, t = t.parent;
		else break;
	}
	n && n.activeBranch === e && (n.vnode.el = r);
}
var yi = {}, bi = () => Object.create(yi), xi = (e) => Object.getPrototypeOf(e) === yi;
function Si(e, t, n, r = !1) {
	let i = {}, a = bi();
	e.propsDefaults = /* @__PURE__ */ Object.create(null), wi(e, t, i, a);
	for (let t in e.propsOptions[0]) t in i || (i[t] = void 0);
	e.props = n ? r ? i : /* @__PURE__ */ Pt(i) : e.type.props ? i : a, e.attrs = a;
}
function Ci(e, t, n, r) {
	let { props: i, attrs: a, vnode: { patchFlag: o } } = e, s = /* @__PURE__ */ F(i), [c] = e.propsOptions, l = !1;
	if ((r || o > 0) && !(o & 16)) {
		if (o & 8) {
			let n = e.vnode.dynamicProps;
			for (let r = 0; r < n.length; r++) {
				let o = n[r];
				if (di(e.emitsOptions, o)) continue;
				let d = t[o];
				if (c) if (u(a, o)) d !== a[o] && (a[o] = d, l = !0);
				else {
					let t = D(o);
					i[t] = Ti(c, s, t, d, e, !1);
				}
				else d !== a[o] && (a[o] = d, l = !0);
			}
		}
	} else {
		wi(e, t, i, a) && (l = !0);
		let r;
		for (let a in s) (!t || !u(t, a) && ((r = O(a)) === a || !u(t, r))) && (c ? n && (n[a] !== void 0 || n[r] !== void 0) && (i[a] = Ti(c, s, a, void 0, e, !0)) : delete i[a]);
		if (a !== s) for (let e in a) (!t || !u(t, e)) && (delete a[e], l = !0);
	}
	l && $e(e.attrs, "set", "");
}
function wi(e, n, r, i) {
	let [a, o] = e.propsOptions, s = !1, c;
	if (n) for (let t in n) {
		if (ee(t)) continue;
		let l = n[t], d;
		a && u(a, d = D(t)) ? !o || !o.includes(d) ? r[d] = l : (c ||= {})[d] = l : di(e.emitsOptions, t) || (!(t in i) || l !== i[t]) && (i[t] = l, s = !0);
	}
	if (o) {
		let n = /* @__PURE__ */ F(r), i = c || t;
		for (let t = 0; t < o.length; t++) {
			let s = o[t];
			r[s] = Ti(a, n, s, i[s], e, !u(i, s));
		}
	}
	return s;
}
function Ti(e, t, n, r, i, a) {
	let o = e[n];
	if (o != null) {
		let e = u(o, "default");
		if (e && r === void 0) {
			let e = o.default;
			if (o.type !== Function && !o.skipFactory && h(e)) {
				let { propsDefaults: a } = i;
				if (n in a) r = a[n];
				else {
					let o = Ea(i);
					r = a[n] = e.call(null, t), o();
				}
			} else r = e;
			i.ce && i.ce._setProp(n, r);
		}
		o[0] && (a && !e ? r = !1 : o[1] && (r === "" || r === O(n)) && (r = !0));
	}
	return r;
}
var Ei = /* @__PURE__ */ new WeakMap();
function Di(e, r, i = !1) {
	let a = i ? Ei : r.propsCache, o = a.get(e);
	if (o) return o;
	let c = e.props, l = {}, f = [], p = !1;
	if (!h(e)) {
		let t = (e) => {
			p = !0;
			let [t, n] = Di(e, r, !0);
			s(l, t), n && f.push(...n);
		};
		!i && r.mixins.length && r.mixins.forEach(t), e.extends && t(e.extends), e.mixins && e.mixins.forEach(t);
	}
	if (!c && !p) return v(e) && a.set(e, n), n;
	if (d(c)) for (let e = 0; e < c.length; e++) {
		let n = D(c[e]);
		Oi(n) && (l[n] = t);
	}
	else if (c) for (let e in c) {
		let t = D(e);
		if (Oi(t)) {
			let n = c[e], r = l[t] = d(n) || h(n) ? { type: n } : s({}, n), i = r.type, a = !1, o = !0;
			if (d(i)) for (let e = 0; e < i.length; ++e) {
				let t = i[e], n = h(t) && t.name;
				if (n === "Boolean") {
					a = !0;
					break;
				}
				n === "String" && (o = !1);
			}
			else a = h(i) && i.name === "Boolean";
			r[0] = a, r[1] = o, (a || u(r, "default")) && f.push(t);
		}
	}
	let m = [l, f];
	return v(e) && a.set(e, m), m;
}
function Oi(e) {
	return e[0] !== "$" && !ee(e);
}
var ki = (e) => e === "_" || e === "_ctx" || e === "$stable", Ai = (e) => d(e) ? e.map(ma) : [ma(e)], ji = (e, t, n) => {
	if (t._n) return t;
	let r = Dn((...e) => Ai(t(...e)), n);
	return r._c = !1, r;
}, Mi = (e, t, n) => {
	let r = e._ctx;
	for (let n in e) {
		if (ki(n)) continue;
		let i = e[n];
		if (h(i)) t[n] = ji(n, i, r);
		else if (i != null) {
			let e = Ai(i);
			t[n] = () => e;
		}
	}
}, Ni = (e, t) => {
	let n = Ai(t);
	e.slots.default = () => n;
}, Pi = (e, t, n) => {
	for (let r in t) (n || !ki(r)) && (e[r] = t[r]);
}, Fi = (e, t, n) => {
	let r = e.slots = bi();
	if (e.vnode.shapeFlag & 32) {
		let e = t._;
		e ? (Pi(r, t, n), n && j(r, "_", e, !0)) : Mi(t, r);
	} else t && Ni(e, t);
}, Ii = (e, n, r) => {
	let { vnode: i, slots: a } = e, o = !0, s = t;
	if (i.shapeFlag & 32) {
		let e = n._;
		e ? r && e === 1 ? o = !1 : Pi(a, n, r) : (o = !n.$stable, Mi(n, a)), s = n;
	} else n && (Ni(e, n), s = { default: 1 });
	if (o) for (let e in a) !ki(e) && s[e] == null && delete a[e];
}, Li = Yi;
function Ri(e) {
	return zi(e);
}
function zi(e, i) {
	let a = se();
	a.__VUE__ = !0;
	let { insert: o, remove: s, patchProp: c, createElement: l, createText: u, createComment: d, setText: f, setElementText: p, parentNode: m, nextSibling: h, setScopeId: g = r, insertStaticContent: _ } = e, v = (e, t, n, r = null, i = null, a = null, o = void 0, s = null, c = !!t.dynamicChildren) => {
		if (e === t) return;
		e && !sa(e, t) && (r = ge(e), fe(e, i, a, !0), e = null), t.patchFlag === -2 && (c = !1, t.dynamicChildren = null);
		let { type: l, ref: u, shapeFlag: d } = t;
		switch (l) {
			case Xi:
				y(e, t, n, r);
				break;
			case Zi:
				b(e, t, n, r);
				break;
			case Qi:
				e ?? x(t, n, r, o);
				break;
			case B:
				k(e, t, n, r, i, a, o, s, c);
				break;
			default: d & 1 ? w(e, t, n, r, i, a, o, s, c) : d & 6 ? A(e, t, n, r, i, a, o, s, c) : (d & 64 || d & 128) && l.process(e, t, n, r, i, a, o, s, c, ye);
		}
		u != null && i ? gr(u, e && e.ref, a, t || e, !t) : u == null && e && e.ref != null && gr(e.ref, null, a, e, !0);
	}, y = (e, t, n, r) => {
		if (e == null) o(t.el = u(t.children), n, r);
		else {
			let n = t.el = e.el;
			t.children !== e.children && f(n, t.children);
		}
	}, b = (e, t, n, r) => {
		e == null ? o(t.el = d(t.children || ""), n, r) : t.el = e.el;
	}, x = (e, t, n, r) => {
		[e.el, e.anchor] = _(e.children, t, n, r, e.el, e.anchor);
	}, S = ({ el: e, anchor: t }, n, r) => {
		let i;
		for (; e && e !== t;) i = h(e), o(e, n, r), e = i;
		o(t, n, r);
	}, C = ({ el: e, anchor: t }) => {
		let n;
		for (; e && e !== t;) n = h(e), s(e), e = n;
		s(t);
	}, w = (e, t, n, r, i, a, o, s, c) => {
		if (t.type === "svg" ? o = "svg" : t.type === "math" && (o = "mathml"), e == null) T(t, n, r, i, a, o, s, c);
		else {
			let n = e.el && e.el._isVueCE ? e.el : null;
			try {
				n && n._beginPatch(), te(e, t, i, a, o, s, c);
			} finally {
				n && n._endPatch();
			}
		}
	}, T = (e, t, n, r, i, a, s, u) => {
		let d, f, { props: m, shapeFlag: h, transition: g, dirs: _ } = e;
		if (d = e.el = l(e.type, a, m && m.is, m), h & 8 ? p(d, e.children) : h & 16 && D(e.children, d, null, r, i, Bi(e, a), s, u), _ && On(e, null, r, "created"), E(d, e, e.scopeId, s, r), m) {
			for (let e in m) e !== "value" && !ee(e) && c(d, e, null, m[e], a, r);
			"value" in m && c(d, "value", null, m.value, a), (f = m.onVnodeBeforeMount) && va(f, r, e);
		}
		_ && On(e, null, r, "beforeMount");
		let v = Hi(i, g);
		v && g.beforeEnter(d), o(d, t, n), ((f = m && m.onVnodeMounted) || v || _) && Li(() => {
			try {
				f && va(f, r, e), v && g.enter(d), _ && On(e, null, r, "mounted");
			} finally {}
		}, i);
	}, E = (e, t, n, r, i) => {
		if (n && g(e, n), r) for (let t = 0; t < r.length; t++) g(e, r[t]);
		if (i) {
			let n = i.subTree;
			if (t === n || Ji(n.type) && (n.ssContent === t || n.ssFallback === t)) {
				let t = i.vnode;
				E(e, t, t.scopeId, t.slotScopeIds, i.parent);
			}
		}
	}, D = (e, t, n, r, i, a, o, s, c = 0) => {
		for (let l = c; l < e.length; l++) {
			let c = e[l] = s ? ha(e[l]) : ma(e[l]);
			v(null, c, t, n, r, i, a, o, s);
		}
	}, te = (e, n, r, i, a, o, s) => {
		let l = n.el = e.el, { patchFlag: u, dynamicChildren: d, dirs: f } = n;
		u |= e.patchFlag & 16;
		let m = e.props || t, h = n.props || t, g;
		if (r && Vi(r, !1), (g = h.onVnodeBeforeUpdate) && va(g, r, n, e), f && On(n, e, r, "beforeUpdate"), r && Vi(r, !0), d && (!e.dynamicChildren || e.dynamicChildren.length !== d.length) && (u = 0, s = !1, d = null), (m.innerHTML && h.innerHTML == null || m.textContent && h.textContent == null) && p(l, ""), d ? O(e.dynamicChildren, d, l, r, i, Bi(n, a), o) : s || ce(e, n, l, null, r, i, Bi(n, a), o, !1), u > 0) {
			if (u & 16) ne(l, m, h, r, a);
			else if (u & 2 && m.class !== h.class && c(l, "class", null, h.class, a), u & 4 && c(l, "style", m.style, h.style, a), u & 8) {
				let e = n.dynamicProps;
				for (let t = 0; t < e.length; t++) {
					let n = e[t], i = m[n], o = h[n];
					(o !== i || n === "value") && c(l, n, i, o, a, r);
				}
			}
			u & 1 && e.children !== n.children && p(l, n.children);
		} else !s && d == null && ne(l, m, h, r, a);
		((g = h.onVnodeUpdated) || f) && Li(() => {
			g && va(g, r, n, e), f && On(n, e, r, "updated");
		}, i);
	}, O = (e, t, n, r, i, a, o) => {
		for (let s = 0; s < t.length; s++) {
			let c = e[s], l = t[s], u = c.el && (c.type === B || !sa(c, l) || c.shapeFlag & 198) ? m(c.el) : n;
			v(c, l, u, null, r, i, a, o, !0);
		}
	}, ne = (e, n, r, i, a) => {
		if (n !== r) {
			if (n !== t) for (let t in n) !ee(t) && !(t in r) && c(e, t, n[t], null, a, i);
			for (let t in r) {
				if (ee(t)) continue;
				let o = r[t], s = n[t];
				o !== s && t !== "value" && c(e, t, s, o, a, i);
			}
			"value" in r && c(e, "value", n.value, r.value, a);
		}
	}, k = (e, t, n, r, i, a, s, c, l) => {
		let d = t.el = e ? e.el : u(""), f = t.anchor = e ? e.anchor : u(""), { patchFlag: p, dynamicChildren: m, slotScopeIds: h } = t;
		h && (c = c ? c.concat(h) : h), e == null ? (o(d, n, r), o(f, n, r), D(t.children || [], n, f, i, a, s, c, l)) : p > 0 && p & 64 && m && e.dynamicChildren && e.dynamicChildren.length === m.length ? (O(e.dynamicChildren, m, n, i, a, s, c), (t.key != null || i && t === i.subTree) && Ui(e, t, !0)) : ce(e, t, n, f, i, a, s, c, l);
	}, A = (e, t, n, r, i, a, o, s, c) => {
		t.slotScopeIds = s, e == null ? t.shapeFlag & 512 ? i.ctx.activate(t, n, r, o, c) : j(t, n, r, i, a, o, c) : ie(e, t, c);
	}, j = (e, t, n, r, i, a, o) => {
		let s = e.component = xa(e, r, i);
		if (yr(e) && (s.ctx.renderer = ye), Aa(s, !1, o), s.asyncDep) {
			if (i && i.registerDep(s, ae, o), !e.el) {
				let r = s.subTree = W(Zi);
				b(null, r, t, n), e.placeholder = r.el;
			}
		} else ae(s, e, t, n, i, a, o);
	}, ie = (e, t, n) => {
		let r = t.component = e.component;
		if (hi(e, t, n)) if (r.asyncDep && !r.asyncResolved) {
			oe(r, t, n);
			return;
		} else r.next = t, r.update();
		else t.el = e.el, r.vnode = t;
	}, ae = (e, t, n, r, i, a, o) => {
		let s = () => {
			if (e.isMounted) {
				let { next: t, bu: n, u: r, parent: s, vnode: c } = e;
				{
					let n = Gi(e);
					if (n) {
						t && (t.el = c.el, oe(e, t, o)), n.asyncDep.then(() => {
							Li(() => {
								e.isUnmounted || l();
							}, i);
						});
						return;
					}
				}
				let u = t, d;
				Vi(e, !1), t ? (t.el = c.el, oe(e, t, o)) : t = c, n && re(n), (d = t.props && t.props.onVnodeBeforeUpdate) && va(d, s, t, c), Vi(e, !0);
				let f = fi(e), p = e.subTree;
				e.subTree = f, v(p, f, m(p.el), ge(p), e, i, a), t.el = f.el, u === null && vi(e, f.el), r && Li(r, i), (d = t.props && t.props.onVnodeUpdated) && Li(() => va(d, s, t, c), i);
			} else {
				let o, { el: s, props: c } = t, { bm: l, m: u, parent: d, root: f, type: p } = e, m = vr(t);
				if (Vi(e, !1), l && re(l), !m && (o = c && c.onVnodeBeforeMount) && va(o, d, t), Vi(e, !0), s && be) {
					let t = () => {
						e.subTree = fi(e), be(s, e.subTree, e, i, null);
					};
					m && p.__asyncHydrate ? p.__asyncHydrate(s, e, t) : t();
				} else {
					f.ce && f.ce._hasShadowRoot() && f.ce._injectChildStyle(p, e.parent ? e.parent.type : void 0);
					let o = e.subTree = fi(e);
					v(null, o, n, r, e, i, a), t.el = o.el;
				}
				if (u && Li(u, i), !m && (o = c && c.onVnodeMounted)) {
					let e = t;
					Li(() => va(o, d, e), i);
				}
				(t.shapeFlag & 256 || d && vr(d.vnode) && d.vnode.shapeFlag & 256) && e.a && Li(e.a, i), e.isMounted = !0, t = n = r = null;
			}
		};
		e.scope.on();
		let c = e.effect = new Ee(s);
		e.scope.off();
		let l = e.update = c.run.bind(c), u = e.job = c.runIfDirty.bind(c);
		u.i = e, u.id = e.uid, c.scheduler = () => _n(u), Vi(e, !0), l();
	}, oe = (e, t, n) => {
		t.component = e;
		let r = e.vnode.props;
		e.vnode = t, e.next = null, Ci(e, t.props, r, n), Ii(e, t.children, n), Ve(), bn(e), He();
	}, ce = (e, t, n, r, i, a, o, s, c = !1) => {
		let l = e && e.children, u = e ? e.shapeFlag : 0, d = t.children, { patchFlag: f, shapeFlag: m } = t;
		if (f > 0) {
			if (f & 128) {
				ue(l, d, n, r, i, a, o, s, c);
				return;
			}
			if (f & 256) {
				le(l, d, n, r, i, a, o, s, c);
				return;
			}
		}
		m & 8 ? (u & 16 && he(l, i, a), d !== l && p(n, d)) : u & 16 ? m & 16 ? ue(l, d, n, r, i, a, o, s, c) : he(l, i, a, !0) : (u & 8 && p(n, ""), m & 16 && D(d, n, r, i, a, o, s, c));
	}, le = (e, t, r, i, a, o, s, c, l) => {
		e ||= n, t ||= n;
		let u = e.length, d = t.length, f = Math.min(u, d), p;
		for (p = 0; p < f; p++) {
			let n = t[p] = l ? ha(t[p]) : ma(t[p]);
			v(e[p], n, r, null, a, o, s, c, l);
		}
		u > d ? he(e, a, o, !0, !1, f) : D(t, r, i, a, o, s, c, l, f);
	}, ue = (e, t, r, i, a, o, s, c, l) => {
		let u = 0, d = t.length, f = e.length - 1, p = d - 1;
		for (; u <= f && u <= p;) {
			let n = e[u], i = t[u] = l ? ha(t[u]) : ma(t[u]);
			if (sa(n, i)) v(n, i, r, null, a, o, s, c, l);
			else break;
			u++;
		}
		for (; u <= f && u <= p;) {
			let n = e[f], i = t[p] = l ? ha(t[p]) : ma(t[p]);
			if (sa(n, i)) v(n, i, r, null, a, o, s, c, l);
			else break;
			f--, p--;
		}
		if (u > f) {
			if (u <= p) {
				let e = p + 1, n = e < d ? t[e].el : i;
				for (; u <= p;) v(null, t[u] = l ? ha(t[u]) : ma(t[u]), r, n, a, o, s, c, l), u++;
			}
		} else if (u > p) for (; u <= f;) fe(e[u], a, o, !0), u++;
		else {
			let m = u, h = u, g = /* @__PURE__ */ new Map();
			for (u = h; u <= p; u++) {
				let e = t[u] = l ? ha(t[u]) : ma(t[u]);
				e.key != null && g.set(e.key, u);
			}
			let _, y = 0, b = p - h + 1, x = !1, S = 0, C = Array(b);
			for (u = 0; u < b; u++) C[u] = 0;
			for (u = m; u <= f; u++) {
				let n = e[u];
				if (y >= b) {
					fe(n, a, o, !0);
					continue;
				}
				let i;
				if (n.key != null) i = g.get(n.key);
				else for (_ = h; _ <= p; _++) if (C[_ - h] === 0 && sa(n, t[_])) {
					i = _;
					break;
				}
				i === void 0 ? fe(n, a, o, !0) : (C[i - h] = u + 1, i >= S ? S = i : x = !0, v(n, t[i], r, null, a, o, s, c, l), y++);
			}
			let w = x ? Wi(C) : n;
			for (_ = w.length - 1, u = b - 1; u >= 0; u--) {
				let e = h + u, n = t[e], f = t[e + 1], p = e + 1 < d ? f.el || qi(f) : i;
				C[u] === 0 ? v(null, n, r, p, a, o, s, c, l) : x && (_ < 0 || u !== w[_] ? de(n, r, p, 2) : _--);
			}
		}
	}, de = (e, t, n, r, i = null) => {
		let { el: a, type: c, transition: l, children: u, shapeFlag: d } = e;
		if (d & 6) {
			de(e.component.subTree, t, n, r);
			return;
		}
		if (d & 128) {
			e.suspense.move(t, n, r);
			return;
		}
		if (d & 64) {
			c.move(e, t, n, ye);
			return;
		}
		if (c === B) {
			o(a, t, n);
			for (let e = 0; e < u.length; e++) de(u[e], t, n, r);
			o(e.anchor, t, n);
			return;
		}
		if (c === Qi) {
			S(e, t, n);
			return;
		}
		if (r !== 2 && d & 1 && l) if (r === 0) l.persisted && !a[Zn] ? o(a, t, n) : (l.beforeEnter(a), o(a, t, n), Li(() => l.enter(a), i));
		else {
			let { leave: r, delayLeave: i, afterLeave: c } = l, u = () => {
				e.ctx.isUnmounted ? s(a) : o(a, t, n);
			}, d = () => {
				let e = a._isLeaving || !!a[Zn];
				a._isLeaving && a[Zn](!0), l.persisted && !e ? u() : r(a, () => {
					u(), c && c();
				});
			};
			i ? i(a, u, d) : d();
		}
		else o(a, t, n);
	}, fe = (e, t, n, r = !1, i = !1) => {
		let { type: a, props: o, ref: s, children: c, dynamicChildren: l, shapeFlag: u, patchFlag: d, dirs: f, cacheIndex: p, memo: m } = e;
		if (d === -2 && (i = !1), s != null && (Ve(), gr(s, null, n, e, !0), He()), p != null && (t.renderCache[p] = void 0), u & 256) {
			t.ctx.deactivate(e);
			return;
		}
		let h = u & 1 && f, g = !vr(e), _;
		if (g && (_ = o && o.onVnodeBeforeUnmount) && va(_, t, e), u & 6) me(e.component, n, r);
		else {
			if (u & 128) {
				e.suspense.unmount(n, r);
				return;
			}
			h && On(e, null, t, "beforeUnmount"), u & 64 ? e.type.remove(e, t, n, ye, r) : l && !l.hasOnce && (a !== B || d > 0 && d & 64) ? he(l, t, n, !1, !0) : (a === B && d & 384 || !i && u & 16) && he(c, t, n), r && M(e);
		}
		let v = m != null && p == null;
		(g && (_ = o && o.onVnodeUnmounted) || h || v) && Li(() => {
			_ && va(_, t, e), h && On(e, null, t, "unmounted"), v && (e.el = null);
		}, n);
	}, M = (e) => {
		let { type: t, el: n, anchor: r, transition: i } = e;
		if (t === B) {
			pe(n, r);
			return;
		}
		if (t === Qi) {
			C(e);
			return;
		}
		let a = () => {
			s(n), i && !i.persisted && i.afterLeave && i.afterLeave();
		};
		if (e.shapeFlag & 1 && i && !i.persisted) {
			let { leave: t, delayLeave: r } = i, o = () => t(n, a);
			r ? r(e.el, a, o) : o();
		} else a();
	}, pe = (e, t) => {
		let n;
		for (; e !== t;) n = h(e), s(e), e = n;
		s(t);
	}, me = (e, t, n) => {
		let { bum: r, scope: i, job: a, subTree: o, um: s, m: c, a: l } = e;
		Ki(c), Ki(l), r && re(r), i.stop(), a && (a.flags |= 8, fe(o, e, t, n)), s && Li(s, t), Li(() => {
			e.isUnmounted = !0;
		}, t);
	}, he = (e, t, n, r = !1, i = !1, a = 0) => {
		for (let o = a; o < e.length; o++) fe(e[o], t, n, r, i);
	}, ge = (e) => {
		if (e.shapeFlag & 6) return ge(e.component.subTree);
		if (e.shapeFlag & 128) return e.suspense.next();
		let t = h(e.anchor || e.el), n = t && t[Rn];
		return n ? h(n) : t;
	}, _e = !1, ve = (e, t, n) => {
		let r;
		e == null ? t._vnode && (fe(t._vnode, null, null, !0), r = t._vnode.component) : v(t._vnode || null, e, t, null, null, null, n), t._vnode = e, _e ||= (_e = !0, bn(r), xn(), !1);
	}, ye = {
		p: v,
		um: fe,
		m: de,
		r: M,
		mt: j,
		mc: D,
		pc: ce,
		pbc: O,
		n: ge,
		o: e
	}, N, be;
	return i && ([N, be] = i(ye)), {
		render: ve,
		hydrate: N,
		createApp: ai(ve, N)
	};
}
function Bi({ type: e, props: t }, n) {
	return n === "svg" && e === "foreignObject" || n === "mathml" && e === "annotation-xml" && t && t.encoding && t.encoding.includes("html") ? void 0 : n;
}
function Vi({ effect: e, job: t }, n) {
	n ? (e.flags |= 32, t.flags |= 4) : (e.flags &= -33, t.flags &= -5);
}
function Hi(e, t) {
	return (!e || e && !e.pendingBranch) && t && !t.persisted;
}
function Ui(e, t, n = !1) {
	let r = e.children, i = t.children;
	if (d(r) && d(i)) for (let e = 0; e < r.length; e++) {
		let t = r[e], a = i[e];
		a.shapeFlag & 1 && !a.dynamicChildren && ((a.patchFlag <= 0 || a.patchFlag === 32) && (a = i[e] = ha(i[e]), a.el = t.el), !n && a.patchFlag !== -2 && Ui(t, a)), a.type === Xi && (a.patchFlag === -1 && (a = i[e] = ha(a)), a.el = t.el), a.type === Zi && !a.el && (a.el = t.el);
	}
}
function Wi(e) {
	let t = e.slice(), n = [0], r, i, a, o, s, c = e.length;
	for (r = 0; r < c; r++) {
		let c = e[r];
		if (c !== 0) {
			if (i = n[n.length - 1], e[i] < c) {
				t[r] = i, n.push(r);
				continue;
			}
			for (a = 0, o = n.length - 1; a < o;) s = a + o >> 1, e[n[s]] < c ? a = s + 1 : o = s;
			c < e[n[a]] && (a > 0 && (t[r] = n[a - 1]), n[a] = r);
		}
	}
	for (a = n.length, o = n[a - 1]; a-- > 0;) n[a] = o, o = t[o];
	return n;
}
function Gi(e) {
	let t = e.subTree.component;
	if (t) return t.asyncDep && !t.asyncResolved ? t : Gi(t);
}
function Ki(e) {
	if (e) for (let t = 0; t < e.length; t++) e[t].flags |= 8;
}
function qi(e) {
	if (e.placeholder) return e.placeholder;
	let t = e.component;
	return t ? qi(t.subTree) : null;
}
var Ji = (e) => e.__isSuspense;
function Yi(e, t) {
	t && t.pendingBranch ? d(e) ? t.effects.push(...e) : t.effects.push(e) : yn(e);
}
var B = /* @__PURE__ */ Symbol.for("v-fgt"), Xi = /* @__PURE__ */ Symbol.for("v-txt"), Zi = /* @__PURE__ */ Symbol.for("v-cmt"), Qi = /* @__PURE__ */ Symbol.for("v-stc"), $i = [], ea = null;
function V(e = !1) {
	$i.push(ea = e ? null : []);
}
function ta() {
	$i.pop(), ea = $i[$i.length - 1] || null;
}
var na = 1;
function ra(e, t = !1) {
	na += e, e < 0 && ea && t && (ea.hasOnce = !0);
}
function ia(e) {
	return e.dynamicChildren = na > 0 ? ea || n : null, ta(), na > 0 && ea && ea.push(e), e;
}
function H(e, t, n, r, i, a) {
	return ia(U(e, t, n, r, i, a, !0));
}
function aa(e, t, n, r, i) {
	return ia(W(e, t, n, r, i, !0));
}
function oa(e) {
	return e ? e.__v_isVNode === !0 : !1;
}
function sa(e, t) {
	return e.type === t.type && e.key === t.key;
}
var ca = ({ key: e }) => e ?? null, la = ({ ref: e, ref_key: t, ref_for: n }) => (typeof e == "number" && (e = "" + e), e == null ? null : g(e) || /* @__PURE__ */ Wt(e) || h(e) ? {
	i: wn,
	r: e,
	k: t,
	f: !!n
} : e);
function U(e, t = null, n = null, r = 0, i = null, a = e === B ? 0 : 1, o = !1, s = !1) {
	let c = {
		__v_isVNode: !0,
		__v_skip: !0,
		type: e,
		props: t,
		key: t && ca(t),
		ref: t && la(t),
		scopeId: Tn,
		slotScopeIds: null,
		children: n,
		component: null,
		suspense: null,
		ssContent: null,
		ssFallback: null,
		dirs: null,
		transition: null,
		el: null,
		anchor: null,
		target: null,
		targetStart: null,
		targetAnchor: null,
		staticCount: 0,
		shapeFlag: a,
		patchFlag: r,
		dynamicProps: i,
		dynamicChildren: null,
		appContext: null,
		ctx: wn
	};
	return s ? (ga(c, n), a & 128 && e.normalize(c)) : n && (c.shapeFlag |= g(n) ? 8 : 16), na > 0 && !o && ea && (c.patchFlag > 0 || a & 6) && c.patchFlag !== 32 && ea.push(c), c;
}
var W = ua;
function ua(e, t = null, n = null, r = 0, i = null, a = !1) {
	if ((!e || e === Ir) && (e = Zi), oa(e)) {
		let r = fa(e, t, !0);
		return n && ga(r, n), na > 0 && !a && ea && (r.shapeFlag & 6 ? ea[ea.indexOf(e)] = r : ea.push(r)), r.patchFlag = -2, r;
	}
	if (za(e) && (e = e.__vccOpts), t) {
		t = da(t);
		let { class: e, style: n } = t;
		e && !g(e) && (t.class = M(e)), v(n) && (/* @__PURE__ */ Bt(n) && !d(n) && (n = s({}, n)), t.style = ce(n));
	}
	let o = g(e) ? 1 : Ji(e) ? 128 : zn(e) ? 64 : v(e) ? 4 : h(e) ? 2 : 0;
	return U(e, t, n, r, i, o, a, !0);
}
function da(e) {
	return e ? /* @__PURE__ */ Bt(e) || xi(e) ? s({}, e) : e : null;
}
function fa(e, t, n = !1, r = !1) {
	let { props: i, ref: a, patchFlag: o, children: s, transition: c } = e, l = t ? _a(i || {}, t) : i, u = {
		__v_isVNode: !0,
		__v_skip: !0,
		type: e.type,
		props: l,
		key: l && ca(l),
		ref: t && t.ref ? n && a ? d(a) ? a.concat(la(t)) : [a, la(t)] : la(t) : a,
		scopeId: e.scopeId,
		slotScopeIds: e.slotScopeIds,
		children: s,
		target: e.target,
		targetStart: e.targetStart,
		targetAnchor: e.targetAnchor,
		staticCount: e.staticCount,
		shapeFlag: e.shapeFlag,
		patchFlag: t && e.type !== B ? o === -1 ? 16 : o | 16 : o,
		dynamicProps: e.dynamicProps,
		dynamicChildren: e.dynamicChildren,
		appContext: e.appContext,
		dirs: e.dirs,
		transition: c,
		component: e.component,
		suspense: e.suspense,
		ssContent: e.ssContent && fa(e.ssContent),
		ssFallback: e.ssFallback && fa(e.ssFallback),
		placeholder: e.placeholder,
		el: e.el,
		anchor: e.anchor,
		ctx: e.ctx,
		ce: e.ce
	};
	return c && r && ur(u, c.clone(u)), u;
}
function G(e = " ", t = 0) {
	return W(Xi, null, e, t);
}
function pa(e, t) {
	let n = W(Qi, null, e);
	return n.staticCount = t, n;
}
function K(e = "", t = !1) {
	return t ? (V(), aa(Zi, null, e)) : W(Zi, null, e);
}
function ma(e) {
	return e == null || typeof e == "boolean" ? W(Zi) : d(e) ? W(B, null, e.slice()) : oa(e) ? ha(e) : W(Xi, null, String(e));
}
function ha(e) {
	return e.el === null && e.patchFlag !== -1 || e.memo ? e : fa(e);
}
function ga(e, t) {
	let n = 0, { shapeFlag: r } = e;
	if (t == null) t = null;
	else if (d(t)) n = 16;
	else if (typeof t == "object") if (r & 65) {
		let n = t.default;
		n && (n._c && (n._d = !1), ga(e, n()), n._c && (n._d = !0));
		return;
	} else {
		n = 32;
		let r = t._;
		!r && !xi(t) ? t._ctx = wn : r === 3 && wn && (wn.slots._ === 1 ? t._ = 1 : (t._ = 2, e.patchFlag |= 1024));
	}
	else if (h(t)) {
		if (r & 65) {
			ga(e, { default: t });
			return;
		}
		t = {
			default: t,
			_ctx: wn
		}, n = 32;
	} else t = String(t), r & 64 ? (n = 16, t = [G(t)]) : n = 8;
	e.children = t, e.shapeFlag |= n;
}
function _a(...e) {
	let t = {};
	for (let n = 0; n < e.length; n++) {
		let r = e[n];
		for (let e in r) if (e === "class") t.class !== r.class && (t.class = M([t.class, r.class]));
		else if (e === "style") t.style = ce([t.style, r.style]);
		else if (a(e)) {
			let n = t[e], i = r[e];
			i && n !== i && !(d(n) && n.includes(i)) ? t[e] = n ? [].concat(n, i) : i : i == null && n == null && !o(e) && (t[e] = i);
		} else e !== "" && (t[e] = r[e]);
	}
	return t;
}
function va(e, t, n, r = null) {
	an(e, t, 7, [n, r]);
}
var ya = ri(), ba = 0;
function xa(e, n, r) {
	let i = e.type, a = (n ? n.appContext : e.appContext) || ya, o = {
		uid: ba++,
		vnode: e,
		type: i,
		parent: n,
		appContext: a,
		root: null,
		next: null,
		subTree: null,
		effect: null,
		update: null,
		job: null,
		scope: new Ce(!0),
		render: null,
		proxy: null,
		exposed: null,
		exposeProxy: null,
		withProxy: null,
		provides: n ? n.provides : Object.create(a.provides),
		ids: n ? n.ids : [
			"",
			0,
			0
		],
		accessCache: null,
		renderCache: [],
		components: null,
		directives: null,
		propsOptions: Di(i, a),
		emitsOptions: ui(i, a),
		emit: null,
		emitted: null,
		propsDefaults: t,
		inheritAttrs: i.inheritAttrs,
		ctx: t,
		data: t,
		props: t,
		attrs: t,
		slots: t,
		refs: t,
		setupState: t,
		setupContext: null,
		suspense: r,
		suspenseId: r ? r.pendingId : 0,
		asyncDep: null,
		asyncResolved: !1,
		isMounted: !1,
		isUnmounted: !1,
		isDeactivated: !1,
		bc: null,
		c: null,
		bm: null,
		m: null,
		bu: null,
		u: null,
		um: null,
		bum: null,
		da: null,
		a: null,
		rtg: null,
		rtc: null,
		ec: null,
		sp: null
	};
	return o.ctx = { _: o }, o.root = n ? n.root : o, o.emit = ci.bind(null, o), e.ce && e.ce(o), o;
}
var Sa = null, Ca = () => Sa || wn, wa, Ta;
{
	let e = se(), t = (t, n) => {
		let r;
		return (r = e[t]) || (r = e[t] = []), r.push(n), (e) => {
			r.length > 1 ? r.forEach((t) => t(e)) : r[0](e);
		};
	};
	wa = t("__VUE_INSTANCE_SETTERS__", (e) => Sa = e), Ta = t("__VUE_SSR_SETTERS__", (e) => ka = e);
}
var Ea = (e) => {
	let t = Sa;
	return wa(e), e.scope.on(), () => {
		e.scope.off(), wa(t);
	};
}, Da = () => {
	Sa && Sa.scope.off(), wa(null);
};
function Oa(e) {
	return e.vnode.shapeFlag & 4;
}
var ka = !1;
function Aa(e, t = !1, n = !1) {
	t && Ta(t);
	let { props: r, children: i } = e.vnode, a = Oa(e);
	Si(e, r, a, t), Fi(e, i, n || t);
	let o = a ? ja(e, t) : void 0;
	return t && Ta(!1), o;
}
function ja(e, t) {
	let n = e.type;
	e.accessCache = /* @__PURE__ */ Object.create(null), e.proxy = new Proxy(e.ctx, Br);
	let { setup: r } = n;
	if (r) {
		Ve();
		let n = e.setupContext = r.length > 1 ? La(e) : null, i = Ea(e), a = rn(r, e, 0, [e.props, n]), o = y(a);
		if (He(), i(), (o || e.sp) && !vr(e) && pr(e), o) {
			if (a.then(Da, Da), t) return a.then((n) => {
				Ma(e, n, t);
			}).catch((t) => {
				on(t, e, 0);
			});
			e.asyncDep = a;
		} else Ma(e, a, t);
	} else Fa(e, t);
}
function Ma(e, t, n) {
	h(t) ? e.type.__ssrInlineRender ? e.ssrRender = t : e.render = t : v(t) && (e.setupState = Jt(t)), Fa(e, n);
}
var Na, Pa;
function Fa(e, t, n) {
	let i = e.type;
	if (!e.render) {
		if (!t && Na && !i.render) {
			let t = i.template || qr(e).template;
			if (t) {
				let { isCustomElement: n, compilerOptions: r } = e.appContext.config, { delimiters: a, compilerOptions: o } = i;
				i.render = Na(t, s(s({
					isCustomElement: n,
					delimiters: a
				}, r), o));
			}
		}
		e.render = i.render || r, Pa && Pa(e);
	}
	{
		let t = Ea(e);
		Ve();
		try {
			Ur(e);
		} finally {
			He(), t();
		}
	}
}
var Ia = { get(e, t) {
	return Qe(e, "get", ""), e[t];
} };
function La(e) {
	return {
		attrs: new Proxy(e.attrs, Ia),
		slots: e.slots,
		emit: e.emit,
		expose: (t) => {
			e.exposed = t || {};
		}
	};
}
function Ra(e) {
	return e.exposed ? e.exposeProxy ||= new Proxy(Jt(Vt(e.exposed)), {
		get(t, n) {
			if (n in t) return t[n];
			if (n in Rr) return Rr[n](e);
		},
		has(e, t) {
			return t in e || t in Rr;
		}
	}) : e.proxy;
}
function za(e) {
	return h(e) && "__vccOpts" in e;
}
var q = (e, t) => /* @__PURE__ */ Xt(e, t, ka);
function Ba(e, t, n) {
	try {
		ra(-1);
		let r = arguments.length;
		return r === 2 ? v(t) && !d(t) ? oa(t) ? W(e, null, [t]) : W(e, t) : W(e, null, t) : (r > 3 ? n = Array.prototype.slice.call(arguments, 2) : r === 3 && oa(n) && (n = [n]), W(e, t, n));
	} finally {
		ra(1);
	}
}
var Va = "3.5.40", Ha = void 0, Ua = typeof window < "u" && window.trustedTypes;
if (Ua) try {
	Ha = /* @__PURE__ */ Ua.createPolicy("vue", { createHTML: (e) => e });
} catch {}
var Wa = Ha ? (e) => Ha.createHTML(e) : (e) => e, Ga = "http://www.w3.org/2000/svg", Ka = "http://www.w3.org/1998/Math/MathML", qa = typeof document < "u" ? document : null, Ja = qa && /* @__PURE__ */ qa.createElement("template"), Ya = {
	insert: (e, t, n) => {
		t.insertBefore(e, n || null);
	},
	remove: (e) => {
		let t = e.parentNode;
		t && t.removeChild(e);
	},
	createElement: (e, t, n, r) => {
		let i = t === "svg" ? qa.createElementNS(Ga, e) : t === "mathml" ? qa.createElementNS(Ka, e) : n ? qa.createElement(e, { is: n }) : qa.createElement(e);
		return e === "select" && r && r.multiple != null && i.setAttribute("multiple", r.multiple), i;
	},
	createText: (e) => qa.createTextNode(e),
	createComment: (e) => qa.createComment(e),
	setText: (e, t) => {
		e.nodeValue = t;
	},
	setElementText: (e, t) => {
		e.textContent = t;
	},
	parentNode: (e) => e.parentNode,
	nextSibling: (e) => e.nextSibling,
	querySelector: (e) => qa.querySelector(e),
	setScopeId(e, t) {
		e.setAttribute(t, "");
	},
	insertStaticContent(e, t, n, r, i, a) {
		let o = n ? n.previousSibling : t.lastChild;
		if (i && (i === a || i.nextSibling)) for (; t.insertBefore(i.cloneNode(!0), n), !(i === a || !(i = i.nextSibling)););
		else {
			Ja.innerHTML = Wa(r === "svg" ? `<svg>${e}</svg>` : r === "mathml" ? `<math>${e}</math>` : e);
			let i = Ja.content;
			if (r === "svg" || r === "mathml") {
				let e = i.firstChild;
				for (; e.firstChild;) i.appendChild(e.firstChild);
				i.removeChild(e);
			}
			t.insertBefore(i, n);
		}
		return [o ? o.nextSibling : t.firstChild, n ? n.previousSibling : t.lastChild];
	}
}, Xa = "transition", Za = "animation", Qa = /* @__PURE__ */ Symbol("_vtc"), $a = {
	name: String,
	type: String,
	css: {
		type: Boolean,
		default: !0
	},
	duration: [
		String,
		Number,
		Object
	],
	enterFromClass: String,
	enterActiveClass: String,
	enterToClass: String,
	appearFromClass: String,
	appearActiveClass: String,
	appearToClass: String,
	leaveFromClass: String,
	leaveActiveClass: String,
	leaveToClass: String
}, eo = /* @__PURE__ */ s({}, tr, $a), to = /* @__PURE__ */ ((e) => (e.displayName = "Transition", e.props = eo, e))((e, { slots: t }) => Ba(ar, io(e), t)), no = (e, t = []) => {
	d(e) ? e.forEach((e) => e(...t)) : e && e(...t);
}, ro = (e) => e ? d(e) ? e.some((e) => e.length > 1) : e.length > 1 : !1;
function io(e) {
	let t = {};
	for (let n in e) n in $a || (t[n] = e[n]);
	if (e.css === !1) return t;
	let { name: n = "v", type: r, duration: i, enterFromClass: a = `${n}-enter-from`, enterActiveClass: o = `${n}-enter-active`, enterToClass: c = `${n}-enter-to`, appearFromClass: l = a, appearActiveClass: u = o, appearToClass: d = c, leaveFromClass: f = `${n}-leave-from`, leaveActiveClass: p = `${n}-leave-active`, leaveToClass: m = `${n}-leave-to` } = e, h = ao(i), g = h && h[0], _ = h && h[1], { onBeforeEnter: v, onEnter: y, onEnterCancelled: b, onLeave: x, onLeaveCancelled: S, onBeforeAppear: C = v, onAppear: w = y, onAppearCancelled: ee = b } = t, T = (e, t, n, r) => {
		e._enterCancelled = r, co(e, t ? d : c), co(e, t ? u : o), n && n();
	}, E = (e, t) => {
		e._isLeaving = !1, co(e, f), co(e, m), co(e, p), t && t();
	}, D = (e) => (t, n) => {
		let i = e ? w : y, o = () => T(t, e, n);
		no(i, [t, o]), lo(() => {
			co(t, e ? l : a), so(t, e ? d : c), ro(i) || fo(t, r, g, o);
		});
	};
	return s(t, {
		onBeforeEnter(e) {
			no(v, [e]), so(e, a), so(e, o);
		},
		onBeforeAppear(e) {
			no(C, [e]), so(e, l), so(e, u);
		},
		onEnter: D(!1),
		onAppear: D(!0),
		onLeave(e, t) {
			e._isLeaving = !0;
			let n = () => E(e, t);
			so(e, f), e._enterCancelled ? (so(e, p), go(e)) : (go(e), so(e, p)), lo(() => {
				e._isLeaving && (co(e, f), so(e, m), ro(x) || fo(e, r, _, n));
			}), no(x, [e, n]);
		},
		onEnterCancelled(e) {
			T(e, !1, void 0, !0), no(b, [e]);
		},
		onAppearCancelled(e) {
			T(e, !0, void 0, !0), no(ee, [e]);
		},
		onLeaveCancelled(e) {
			E(e), no(S, [e]);
		}
	});
}
function ao(e) {
	if (e == null) return null;
	if (v(e)) return [oo(e.enter), oo(e.leave)];
	{
		let t = oo(e);
		return [t, t];
	}
}
function oo(e) {
	return ae(e);
}
function so(e, t) {
	t.split(/\s+/).forEach((t) => t && e.classList.add(t)), (e[Qa] || (e[Qa] = /* @__PURE__ */ new Set())).add(t);
}
function co(e, t) {
	t.split(/\s+/).forEach((t) => t && e.classList.remove(t));
	let n = e[Qa];
	n && (n.delete(t), n.size || (e[Qa] = void 0));
}
function lo(e) {
	requestAnimationFrame(() => {
		requestAnimationFrame(e);
	});
}
var uo = 0;
function fo(e, t, n, r) {
	let i = e._endId = ++uo, a = () => {
		i === e._endId && r();
	};
	if (n != null) return setTimeout(a, n);
	let { type: o, timeout: s, propCount: c } = po(e, t);
	if (!o) return r();
	let l = o + "end", u = 0, d = () => {
		e.removeEventListener(l, f), a();
	}, f = (t) => {
		t.target === e && ++u >= c && d();
	};
	setTimeout(() => {
		u < c && d();
	}, s + 1), e.addEventListener(l, f);
}
function po(e, t) {
	let n = window.getComputedStyle(e), r = (e) => (n[e] || "").split(", "), i = r(`${Xa}Delay`), a = r(`${Xa}Duration`), o = mo(i, a), s = r(`${Za}Delay`), c = r(`${Za}Duration`), l = mo(s, c), u = null, d = 0, f = 0;
	t === Xa ? o > 0 && (u = Xa, d = o, f = a.length) : t === Za ? l > 0 && (u = Za, d = l, f = c.length) : (d = Math.max(o, l), u = d > 0 ? o > l ? Xa : Za : null, f = u ? u === Xa ? a.length : c.length : 0);
	let p = u === Xa && /\b(?:transform|all)(?:,|$)/.test(r(`${Xa}Property`).toString());
	return {
		type: u,
		timeout: d,
		propCount: f,
		hasTransform: p
	};
}
function mo(e, t) {
	for (; e.length < t.length;) e = e.concat(e);
	return Math.max(...t.map((t, n) => ho(t) + ho(e[n])));
}
function ho(e) {
	return e === "auto" ? 0 : Number(e.slice(0, -1).replace(",", ".")) * 1e3;
}
function go(e) {
	return (e ? e.ownerDocument : document).body.offsetHeight;
}
function _o(e, t, n) {
	let r = e[Qa];
	r && (t = (t ? [t, ...r] : [...r]).join(" ")), t == null ? e.removeAttribute("class") : n ? e.setAttribute("class", t) : e.className = t;
}
var vo = /* @__PURE__ */ Symbol("_vod"), yo = /* @__PURE__ */ Symbol("_vsh"), bo = /* @__PURE__ */ Symbol(""), xo = /(?:^|;)\s*display\s*:/;
function So(e, t, n) {
	let r = e.style, i = g(n), a = !1;
	if (n && !i) {
		if (t) if (g(t)) for (let e of t.split(";")) {
			let t = e.slice(0, e.indexOf(":")).trim();
			n[t] ?? wo(r, t, "");
		}
		else for (let e in t) n[e] ?? wo(r, e, "");
		for (let i in n) {
			i === "display" && (a = !0);
			let o = n[i];
			o == null ? wo(r, i, "") : Oo(e, i, !g(t) && t ? t[i] : void 0, o) || wo(r, i, o);
		}
	} else if (i) {
		if (t !== n) {
			let e = r[bo];
			e && (n += ";" + e), r.cssText = n, a = xo.test(n);
		}
	} else t && e.removeAttribute("style");
	vo in e && (e[vo] = a ? r.display : "", e[yo] && (r.display = "none"));
}
var Co = /\s*!important$/;
function wo(e, t, n) {
	if (d(n)) n.forEach((n) => wo(e, t, n));
	else if (n ??= "", t.startsWith("--")) e.setProperty(t, n);
	else {
		let r = Do(e, t);
		Co.test(n) ? e.setProperty(O(r), n.replace(Co, ""), "important") : e[r] = n;
	}
}
var To = [
	"Webkit",
	"Moz",
	"ms"
], Eo = {};
function Do(e, t) {
	let n = Eo[t];
	if (n) return n;
	let r = D(t);
	if (r !== "filter" && r in e) return Eo[t] = r;
	r = ne(r);
	for (let n = 0; n < To.length; n++) {
		let i = To[n] + r;
		if (i in e) return Eo[t] = i;
	}
	return t;
}
function Oo(e, t, n, r) {
	return e.tagName === "TEXTAREA" && (t === "width" || t === "height") && g(r) && n === r;
}
var ko = "http://www.w3.org/1999/xlink";
function Ao(e, t, n, r, i, a = me(t)) {
	r && t.startsWith("xlink:") ? n == null ? e.removeAttributeNS(ko, t.slice(6, t.length)) : e.setAttributeNS(ko, t, n) : n == null || a && !he(n) ? e.removeAttribute(t) : e.setAttribute(t, a ? "" : _(n) ? String(n) : n);
}
function jo(e, t, n, r, i) {
	if (t === "innerHTML" || t === "textContent") {
		n != null && (e[t] = t === "innerHTML" ? Wa(n) : n);
		return;
	}
	let a = e.tagName;
	if (t === "value" && a !== "PROGRESS" && !a.includes("-")) {
		let r = a === "OPTION" ? e.getAttribute("value") || "" : e.value, i = n == null ? e.type === "checkbox" ? "on" : "" : String(n);
		(r !== i || !("_value" in e)) && (e.value = i), n ?? e.removeAttribute(t), e._value = n;
		return;
	}
	let o = !1;
	if (n === "" || n == null) {
		let r = typeof e[t];
		r === "boolean" ? n = he(n) : n == null && r === "string" ? (n = "", o = !0) : r === "number" && (n = 0, o = !0);
	}
	try {
		e[t] = n;
	} catch {}
	o && e.removeAttribute(i || t);
}
function Mo(e, t, n, r) {
	e.addEventListener(t, n, r);
}
function No(e, t, n, r) {
	e.removeEventListener(t, n, r);
}
var Po = /* @__PURE__ */ Symbol("_vei");
function Fo(e, t, n, r, i = null) {
	let a = e[Po] || (e[Po] = {}), o = a[t];
	if (r && o) o.value = r;
	else {
		let [n, s] = Ro(t);
		r ? Mo(e, n, a[t] = Ho(r, i), s) : o && (No(e, n, o, s), a[t] = void 0);
	}
}
var Io = /(Once|Passive|Capture)$/, Lo = /^on:?(?:Once|Passive|Capture)$/;
function Ro(e) {
	let t, n;
	for (; (n = e.match(Io)) && !Lo.test(e);) t ||= {}, e = e.slice(0, e.length - n[1].length), t[n[1].toLowerCase()] = !0;
	return [e[2] === ":" ? e.slice(3) : O(e.slice(2)), t];
}
var zo = 0, Bo = /* @__PURE__ */ Promise.resolve(), Vo = () => zo ||= (Bo.then(() => zo = 0), Date.now());
function Ho(e, t) {
	let n = (e) => {
		if (!e._vts) e._vts = Date.now();
		else if (e._vts <= n.attached) return;
		let r = n.value;
		if (d(r)) {
			let n = e.stopImmediatePropagation;
			e.stopImmediatePropagation = () => {
				n.call(e), e._stopped = !0;
			};
			let i = r.slice(), a = [e];
			for (let n = 0; n < i.length && !e._stopped; n++) {
				let e = i[n];
				e && an(e, t, 5, a);
			}
		} else an(r, t, 5, [e]);
	};
	return n.value = e, n.attached = Vo(), n;
}
var Uo = (e) => e.charCodeAt(0) === 111 && e.charCodeAt(1) === 110 && e.charCodeAt(2) > 96 && e.charCodeAt(2) < 123, Wo = (e, t, n, r, i, s) => {
	let c = i === "svg";
	t === "class" ? _o(e, r, c) : t === "style" ? So(e, n, r) : a(t) ? o(t) || Fo(e, t, n, r, s) : (t[0] === "." ? (t = t.slice(1), !0) : t[0] === "^" ? (t = t.slice(1), !1) : Go(e, t, r, c)) ? (jo(e, t, r), !e.tagName.includes("-") && (t === "value" || t === "checked" || t === "selected") && Ao(e, t, r, c, s, t !== "value")) : e._isVueCE && (Ko(e, t) || e._def.__asyncLoader && (/[A-Z]/.test(t) || !g(r))) ? jo(e, D(t), r, s, t) : (t === "true-value" ? e._trueValue = r : t === "false-value" && (e._falseValue = r), Ao(e, t, r, c));
};
function Go(e, t, n, r) {
	if (r) return !!(t === "innerHTML" || t === "textContent" || t in e && Uo(t) && h(n));
	if (t === "spellcheck" || t === "draggable" || t === "translate" || t === "autocorrect" || t === "sandbox" && e.tagName === "IFRAME" || t === "form" || t === "list" && e.tagName === "INPUT" || t === "type" && e.tagName === "TEXTAREA") return !1;
	if (t === "width" || t === "height") {
		let t = e.tagName;
		if (t === "IMG" || t === "VIDEO" || t === "CANVAS" || t === "SOURCE") return !1;
	}
	return Uo(t) && g(n) ? !1 : t in e;
}
function Ko(e, t) {
	let n = e._def.props;
	if (!n) return !1;
	let r = D(t);
	return Array.isArray(n) ? n.some((e) => D(e) === r) : Object.keys(n).some((e) => D(e) === r);
}
var qo = (e) => {
	let t = e.props["onUpdate:modelValue"] || !1;
	return d(t) ? (e) => re(t, e) : t;
};
function Jo(e) {
	e.target.composing = !0;
}
function Yo(e) {
	let t = e.target;
	t.composing && (t.composing = !1, t.dispatchEvent(new Event("input")));
}
var Xo = /* @__PURE__ */ Symbol("_assign");
function Zo(e, t, n) {
	return t && (e = e.trim()), n && (e = ie(e)), e;
}
var Qo = {
	created(e, { modifiers: { lazy: t, trim: n, number: r } }, i) {
		e[Xo] = qo(i);
		let a = r || i.props && i.props.type === "number";
		Mo(e, t ? "change" : "input", (t) => {
			t.target.composing || e[Xo](Zo(e.value, n, a));
		}), (n || a) && Mo(e, "change", () => {
			e.value = Zo(e.value, n, a);
		}), t || (Mo(e, "compositionstart", Jo), Mo(e, "compositionend", Yo), Mo(e, "change", Yo));
	},
	mounted(e, { value: t }) {
		e.value = t ?? "";
	},
	beforeUpdate(e, { value: t, oldValue: n, modifiers: { lazy: r, trim: i, number: a } }, o) {
		if (e[Xo] = qo(o), e.composing) return;
		let s = (a || e.type === "number") && !/^0\d/.test(e.value) ? ie(e.value) : e.value, c = t ?? "";
		if (s === c) return;
		let l = e.getRootNode();
		(l instanceof Document || l instanceof ShadowRoot) && l.activeElement === e && e.type !== "range" && (r && t === n || i && e.value.trim() === c) || (e.value = c);
	}
}, $o = {
	deep: !0,
	created(e, t, n) {
		e[Xo] = qo(n), Mo(e, "change", () => {
			let t = e._modelValue, n = rs(e), r = e.checked, i = e[Xo];
			if (d(t)) {
				let e = ve(t, n), a = e !== -1;
				if (r && !a) i(t.concat(n));
				else if (!r && a) {
					let n = [...t];
					n.splice(e, 1), i(n);
				}
			} else if (p(t)) {
				let e = new Set(t);
				r ? e.add(n) : e.delete(n), i(e);
			} else i(is(e, r));
		});
	},
	mounted: es,
	beforeUpdate(e, t, n) {
		e[Xo] = qo(n), es(e, t, n);
	}
};
function es(e, { value: t, oldValue: n }, r) {
	e._modelValue = t;
	let i;
	if (d(t)) i = ve(t, r.props.value) > -1;
	else if (p(t)) i = t.has(r.props.value);
	else {
		if (t === n) return;
		i = _e(t, is(e, !0));
	}
	e.checked !== i && (e.checked = i);
}
var ts = {
	deep: !0,
	created(e, { value: t, modifiers: { number: n } }, r) {
		e._modelValue = t, Mo(e, "change", () => {
			let t = Array.prototype.filter.call(e.options, (e) => e.selected).map((e) => n ? ie(rs(e)) : rs(e));
			e[Xo](e.multiple ? p(e._modelValue) ? new Set(t) : t : t[0]), e._assigning = !0, hn(() => {
				e._assigning = !1;
			});
		}), e[Xo] = qo(r);
	},
	mounted(e, { value: t }) {
		ns(e, t);
	},
	beforeUpdate(e, { value: t }, n) {
		e._modelValue = t, e[Xo] = qo(n);
	},
	updated(e, { value: t }) {
		e._assigning || ns(e, t);
	}
};
function ns(e, t) {
	let n = e.multiple, r = d(t);
	if (!(n && !r && !p(t))) {
		for (let i = 0, a = e.options.length; i < a; i++) {
			let a = e.options[i], o = rs(a);
			if (n) if (r) {
				let e = typeof o;
				a.selected = e === "string" || e === "number" ? t.some((e) => String(e) === String(o)) : ve(t, o) > -1;
			} else a.selected = t.has(o);
			else if (_e(rs(a), t)) {
				e.selectedIndex !== i && (e.selectedIndex = i);
				return;
			}
		}
		!n && e.selectedIndex !== -1 && (e.selectedIndex = -1);
	}
}
function rs(e) {
	return "_value" in e ? e._value : e.value;
}
function is(e, t) {
	let n = t ? "_trueValue" : "_falseValue";
	return n in e ? e[n] : t;
}
var as = [
	"ctrl",
	"shift",
	"alt",
	"meta"
], os = {
	stop: (e) => e.stopPropagation(),
	prevent: (e) => e.preventDefault(),
	self: (e) => e.target !== e.currentTarget,
	ctrl: (e) => !e.ctrlKey,
	shift: (e) => !e.shiftKey,
	alt: (e) => !e.altKey,
	meta: (e) => !e.metaKey,
	left: (e) => "button" in e && e.button !== 0,
	middle: (e) => "button" in e && e.button !== 1,
	right: (e) => "button" in e && e.button !== 2,
	exact: (e, t) => as.some((n) => e[`${n}Key`] && !t.includes(n))
}, ss = (e, t) => {
	if (!e) return e;
	let n = e._withMods ||= {}, r = t.join(".");
	return n[r] || (n[r] = ((n, ...r) => {
		for (let e = 0; e < t.length; e++) {
			let r = os[t[e]];
			if (r && r(n, t)) return;
		}
		return e(n, ...r);
	}));
}, cs = {
	esc: "escape",
	space: " ",
	up: "arrow-up",
	left: "arrow-left",
	right: "arrow-right",
	down: "arrow-down",
	delete: "backspace"
}, ls = (e, t) => {
	let n = e._withKeys ||= {}, r = t.join(".");
	return n[r] || (n[r] = ((n) => {
		if (!("key" in n)) return;
		let r = O(n.key);
		if (t.some((e) => e === r || cs[e] === r)) return e(n);
	}));
}, us = /* @__PURE__ */ s({ patchProp: Wo }, Ya), ds;
function fs() {
	return ds ||= Ri(us);
}
var ps = ((...e) => {
	let t = fs().createApp(...e), { mount: n } = t;
	return t.mount = (e) => {
		let r = hs(e);
		if (!r) return;
		let i = t._component;
		!h(i) && !i.render && !i.template && (i.template = r.innerHTML), r.nodeType === 1 && (r.textContent = "");
		let a = n(r, !1, ms(r));
		return r instanceof Element && (r.removeAttribute("v-cloak"), r.setAttribute("data-v-app", "")), a;
	}, t;
});
function ms(e) {
	if (e instanceof SVGElement) return "svg";
	if (typeof MathMLElement == "function" && e instanceof MathMLElement) return "mathml";
}
function hs(e) {
	return g(e) ? document.querySelector(e) : e;
}
//#endregion
//#region src/api.ts
var gs = /* @__PURE__ */ new Map();
async function _s(e, t = {}) {
	let n = await fetch(e, {
		credentials: "same-origin",
		cache: "no-store",
		...t,
		headers: {
			Accept: "application/json",
			...t.headers || {}
		}
	}), r = (n.headers.get("content-type") || "").includes("application/json") ? await n.json() : await n.text();
	if (!n.ok) {
		let e = typeof r == "object" && r ? r.error || r.detail || r.message : r;
		throw Error(String(e || `Request failed (${n.status})`));
	}
	return r;
}
function vs(e) {
	let t = gs.get(e);
	if (t) return t;
	let n = (async () => {
		let t = new AbortController(), n = window.setTimeout(() => t.abort(), e === "/api/data" || e === "/api/community/status?storage=true" ? 12e4 : 2e4);
		try {
			return await _s(e, { signal: t.signal });
		} finally {
			window.clearTimeout(n), gs.delete(e);
		}
	})();
	return gs.set(e, n), n;
}
function ys(e, t = {}) {
	return _s(e, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify(t)
	});
}
function bs(e, t) {
	return _s(e, {
		method: "PUT",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify(t)
	});
}
//#endregion
//#region src/components/UiIcon.vue?vue&type=script&setup=true&lang.ts
var xs = {
	class: "ui-icon",
	viewBox: "0 0 24 24",
	width: "17",
	height: "17",
	fill: "none",
	stroke: "currentColor",
	"stroke-width": "1.6",
	"stroke-linecap": "round",
	"stroke-linejoin": "round",
	"aria-hidden": "true"
}, Ss = {
	key: 0,
	d: "m3 10 9-7 9 7v10H3V10Zm6 10v-7h6v7"
}, Cs = {
	key: 1,
	d: "M4 9v6m4-10v14m4-17v20m4-17v14m4-10v6"
}, ws = {
	key: 2,
	d: "M12 5v14M5 12h14"
}, Ts = {
	key: 3,
	d: "M20 12H4m7-7-7 7 7 7"
}, Es = {
	key: 4,
	d: "M4 12h16m-7-7 7 7-7 7"
}, Ds = {
	key: 5,
	d: "M20 7v5h-5M4 17v-5h5m-4-5a8 8 0 0 1 13-3l2 3M4 17l2 3a8 8 0 0 0 13-3"
}, Os = {
	key: 6,
	d: "M2 12h4l3-9 6 18 3-9h4"
}, ks = {
	key: 7,
	d: "M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"
}, As = {
	key: 8,
	d: "M14 3h7v7m0-7-11 11M9 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4"
}, js = {
	key: 9,
	d: "M3 7V5a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7Z"
}, Ms = {
	key: 12,
	d: "m3 4-2 12v5h22v-5L21 4H3Zm-2 12h7l2 3h4l2-3h7"
}, Ns = {
	key: 13,
	d: "M3 3v6h6M3 9a9 9 0 1 1-1 7M12 7v5l4 2"
}, Ps = {
	key: 15,
	d: "m10 13 4-4m-6 6-2 2a4 4 0 0 1-6-6l5-5a4 4 0 0 1 6 0m2 2 2-2a4 4 0 0 1 6 6l-5 5a4 4 0 0 1-6 0"
}, Fs = {
	key: 16,
	x: "4",
	y: "4",
	width: "16",
	height: "16",
	rx: "2"
}, Is = {
	key: 17,
	d: "M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7"
}, Ls = {
	key: 19,
	cx: "12",
	cy: "12",
	r: "8"
}, J = /* @__PURE__ */ fr({
	__name: "UiIcon",
	props: { name: {} },
	setup(e) {
		return (t, n) => (V(), H("svg", xs, [e.name === "home" ? (V(), H("path", Ss)) : e.name === "wave" ? (V(), H("path", Cs)) : e.name === "plus" ? (V(), H("path", ws)) : e.name === "back" ? (V(), H("path", Ts)) : e.name === "next" ? (V(), H("path", Es)) : e.name === "refresh" ? (V(), H("path", Ds)) : e.name === "activity" ? (V(), H("path", Os)) : e.name === "download" ? (V(), H("path", ks)) : e.name === "external" ? (V(), H("path", As)) : e.name === "folder" ? (V(), H("path", js)) : e.name === "file" ? (V(), H(B, { key: 10 }, [n[0] ||= U("path", { d: "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8l-6-6Z" }, null, -1), n[1] ||= U("path", { d: "M14 2v6h6M8 13h8M8 17h5" }, null, -1)], 64)) : e.name === "copy" ? (V(), H(B, { key: 11 }, [n[2] ||= U("rect", {
			x: "8",
			y: "8",
			width: "13",
			height: "13",
			rx: "2"
		}, null, -1), n[3] ||= U("path", { d: "M16 8V3H3v13h5" }, null, -1)], 64)) : e.name === "inbox" ? (V(), H("path", Ms)) : e.name === "history" ? (V(), H("path", Ns)) : e.name === "check" ? (V(), H(B, { key: 14 }, [n[4] ||= U("circle", {
			cx: "12",
			cy: "12",
			r: "9"
		}, null, -1), n[5] ||= U("path", { d: "m8 12 3 3 5-6" }, null, -1)], 64)) : e.name === "link" ? (V(), H("path", Ps)) : e.name === "stop" ? (V(), H("rect", Fs)) : e.name === "trash" ? (V(), H("path", Is)) : e.name === "settings" ? (V(), H(B, { key: 18 }, [
			n[6] ||= U("path", { d: "M4 6h16M4 12h16M4 18h16" }, null, -1),
			n[7] ||= U("circle", {
				cx: "8",
				cy: "6",
				r: "2"
			}, null, -1),
			n[8] ||= U("circle", {
				cx: "16",
				cy: "12",
				r: "2"
			}, null, -1),
			n[9] ||= U("circle", {
				cx: "10",
				cy: "18",
				r: "2"
			}, null, -1)
		], 64)) : (V(), H("circle", Ls))]));
	}
}), Rs = {
	class: "community-view",
	"aria-labelledby": "community-title"
}, zs = { class: "workspace-heading" }, Bs = {
	key: 0,
	role: "alert",
	class: "community-error"
}, Vs = {
	key: 1,
	role: "status",
	class: "community-notice"
}, Hs = {
	key: 2,
	class: "loading-panel",
	role: "status"
}, Us = { class: "community-stats" }, Ws = { class: "community-stat-word" }, Gs = { class: "community-columns" }, Ks = { class: "community-panel" }, qs = { class: "row" }, Js = {
	key: 0,
	class: "pill success"
}, Ys = { key: 0 }, Xs = { key: 1 }, Zs = { class: "row community-actions" }, Qs = ["disabled"], $s = ["disabled"], ec = ["disabled"], tc = {
	key: 2,
	class: "community-signin"
}, nc = { class: "row" }, rc = { class: "community-code" }, ic = {
	class: "button primary",
	href: "https://github.com/login/device",
	target: "_blank",
	rel: "noopener noreferrer"
}, ac = ["disabled"], oc = { class: "community-panel" }, sc = { class: "row" }, cc = { class: "community-field" }, lc = ["disabled"], uc = { class: "row community-actions" }, dc = ["disabled"], fc = { class: "community-panel community-runtime" }, pc = { role: "status" }, mc = {
	key: 0,
	class: "muted"
}, hc = ["value"], gc = { class: "community-controls" }, _c = ["disabled"], vc = ["disabled"], yc = ["disabled"], bc = { class: "community-panel" }, xc = { class: "community-section-heading" }, Sc = ["disabled"], Cc = {
	key: 0,
	class: "muted"
}, wc = { class: "community-panel" }, Tc = {
	key: 0,
	class: "community-history"
}, Ec = ["href"], Dc = {
	key: 1,
	class: "community-empty"
}, Oc = {
	key: 0,
	class: "row"
}, kc = {
	key: 1,
	class: "muted"
}, Ac = { class: "community-cleanup-size" }, jc = { class: "row community-actions" }, Mc = ["disabled"], Nc = ["disabled"], Pc = { class: "row" }, Fc = /*@__PURE__*/ fr({
	__name: "CommunityTraining",
	emits: ["pocket"],
	setup(e, { emit: t }) {
		let n = t, r = /* @__PURE__ */ I(null), i = /* @__PURE__ */ I(""), a = /* @__PURE__ */ I(""), o = /* @__PURE__ */ I(""), s = /* @__PURE__ */ I(!1), c = /* @__PURE__ */ I(""), l = /* @__PURE__ */ I(!1), u = /* @__PURE__ */ I(!1), d = /* @__PURE__ */ I(!1), f = /* @__PURE__ */ I(!1), p = /* @__PURE__ */ I(null), m = /* @__PURE__ */ I(null), h = /* @__PURE__ */ I(!1), g, _ = !1, v = 0, y = q(() => r.value ? r.value.running ? r.value.config.enabled ? "Contributing" : "Finishing current job" : r.value.stage === "needs_attention" ? "Needs attention" : r.value.config.enabled ? "Waiting for work" : "Paused" : "Connecting"), b = q(() => (r.value?.storage.reclaimable_bytes || 0) + (u.value && r.value?.storage.unfinished_bytes || 0)), x = q(() => {
			let e = r.value?.progress?.percent;
			return typeof e == "number" && Number.isFinite(e) ? Math.max(0, Math.min(100, e)) : null;
		});
		function S(e) {
			if (!e) return "0 B";
			let t = [
				"B",
				"KiB",
				"MiB",
				"GiB",
				"TiB"
			], n = Math.min(4, Math.floor(Math.log(e) / Math.log(1024)));
			return `${(e / 1024 ** n).toFixed(+(n > 1))} ${t[n]}`;
		}
		function C(e) {
			return e ? new Date(e).toLocaleString() : "";
		}
		function w(e) {
			r.value = e, l.value || (c.value = e.config.worker_name);
		}
		async function ee(e = !1) {
			let t = v;
			try {
				let n = await vs(`/api/community/status${e ? "?storage=true" : ""}`);
				!_ && t === v && (w(n), a.value = "");
			} catch (e) {
				_ || (a.value = e instanceof Error ? e.message : "Worker status is unavailable.");
			}
		}
		async function T() {
			await ee(), _ || (g = setTimeout(() => void T(), 2500));
		}
		async function E(e, t = {}) {
			v += 1, s.value = !0, i.value = "", o.value = "";
			try {
				let n = await ys(`/api/community/${e}`, t);
				if (_) return;
				e === "settings" && (l.value = !1), e === "cleanup" && (o.value = `Removed ${n.result?.removed_jobs || 0} community job folders and reclaimed ${S(n.result?.reclaimed_bytes || 0)}.`, d.value = !1), e === "connect" && (h.value = !1), w(n);
			} catch (e) {
				_ || (i.value = e instanceof Error ? e.message : "The operation could not finish.");
			} finally {
				s.value = !1;
			}
		}
		async function D() {
			l.value && (await E("settings", { worker_name: c.value }), i.value) || await E("enable");
		}
		async function te() {
			s.value = !0, i.value = "";
			try {
				await ee(!0), d.value = !a.value;
			} finally {
				s.value = !1;
			}
		}
		async function O() {
			try {
				await navigator.clipboard.writeText(r.value?.auth.user_code || ""), h.value = !0;
			} catch {
				i.value = "Select the code and copy it into GitHub.";
			}
		}
		return Nn(d, async (e) => {
			await hn(), e ? p.value?.showModal() : p.value?.close();
		}), Nn(f, async (e) => {
			await hn(), e ? m.value?.showModal() : m.value?.close();
		}), Dr(() => void T()), Ar(() => {
			_ = !0, g && clearTimeout(g);
		}), (e, t) => (V(), H("section", Rs, [
			U("header", zs, [t[19] ||= U("div", null, [
				U("span", { class: "eyebrow" }, "Train together"),
				U("h2", { id: "community-title" }, "Community training"),
				U("p", null, "Put this trainer to work on requested wake words. Your personal words keep their own workspace.")
			], -1), U("span", { class: M(["pill", r.value?.running ? "success" : r.value?.stage === "needs_attention" ? "warning" : ""]) }, N(y.value), 3)]),
			i.value || a.value ? (V(), H("p", Bs, N(i.value || a.value), 1)) : K("", !0),
			o.value ? (V(), H("p", Vs, N(o.value), 1)) : K("", !0),
			r.value ? (V(), H(B, { key: 3 }, [
				U("div", Us, [
					U("article", null, [
						t[20] ||= U("span", { class: "eyebrow" }, "Your contributions here", -1),
						U("strong", null, N(r.value.completed_words.toLocaleString()), 1),
						t[21] ||= U("span", null, "words trained & published", -1),
						t[22] ||= U("small", null, "Count stays after cleanup.", -1)
					]),
					U("article", null, [
						t[23] ||= U("span", { class: "eyebrow" }, "Current work", -1),
						U("strong", Ws, N(r.value.active?.phrase || (r.value.config.enabled ? "Listening for requests" : "Taking a break")), 1),
						U("span", null, N(r.value.active ? `Request #${r.value.active.issue}` : "One training job at a time"), 1),
						t[24] ||= U("small", null, "Shared queue with Mac and NVIDIA workers.", -1)
					]),
					U("article", null, [
						t[25] ||= U("span", { class: "eyebrow" }, "Space you can reclaim", -1),
						U("strong", null, N(S(r.value.storage.reclaimable_bytes)), 1),
						U("span", null, "from " + N(r.value.storage.completed_jobs) + " published jobs", 1),
						t[26] ||= U("small", null, "Shared downloads stay available.", -1)
					])
				]),
				U("div", Gs, [U("section", Ks, [
					U("div", qs, [
						W(J, { name: "link" }),
						t[27] ||= U("h3", null, "GitHub connection", -1),
						r.value.can_write ? (V(), H("span", Js, "Ready")) : K("", !0)
					]),
					r.value.account ? (V(), H("p", Ys, [
						t[28] ||= G("Connected as ", -1),
						U("strong", null, N(r.value.account), 1),
						t[29] ||= G(".", -1)
					])) : (V(), H("p", Xs, "Connect the account you want to publish community models with.")),
					t[32] ||= U("p", { class: "muted" }, [
						G("Your account needs collaborator write access to "),
						U("a", {
							href: "https://github.com/TaterTotterson/Tater-Wake-Words",
							target: "_blank",
							rel: "noopener noreferrer"
						}, "Tater-Wake-Words"),
						G(". Sign-in alone does not grant access.")
					], -1),
					U("div", Zs, [
						U("button", {
							type: "button",
							disabled: s.value || r.value.auth.busy || r.value.running,
							onClick: t[0] ||= (e) => E("connect")
						}, N(r.value.account ? "Reconnect GitHub" : "Connect GitHub"), 9, Qs),
						U("button", {
							type: "button",
							disabled: s.value || r.value.auth.busy || r.value.running,
							onClick: t[1] ||= (e) => E("check")
						}, "Check access", 8, $s),
						r.value.account ? (V(), H("button", {
							key: 0,
							type: "button",
							disabled: s.value || r.value.auth.busy || r.value.running || r.value.config.enabled,
							onClick: t[2] ||= (e) => E("disconnect")
						}, "Disconnect", 8, ec)) : K("", !0)
					]),
					r.value.auth.user_code ? (V(), H("div", tc, [
						t[31] ||= U("p", null, "Enter this code on GitHub:", -1),
						U("div", nc, [U("strong", rc, N(r.value.auth.user_code), 1), U("button", {
							type: "button",
							onClick: O
						}, N(h.value ? "Copied" : "Copy code"), 1)]),
						U("a", ic, [t[30] ||= G("Open GitHub sign-in", -1), W(J, { name: "external" })])
					])) : K("", !0),
					r.value.auth.message ? (V(), H("p", {
						key: 3,
						role: "status",
						class: M({ "community-error": r.value.auth.error })
					}, N(r.value.auth.message), 3)) : K("", !0),
					r.value.auth.busy ? (V(), H("button", {
						key: 4,
						type: "button",
						disabled: s.value,
						onClick: t[3] ||= (e) => E("cancel_auth")
					}, "Cancel sign-in", 8, ac)) : K("", !0)
				]), U("section", oc, [
					U("div", sc, [W(J, { name: "settings" }), t[33] ||= U("h3", null, "Worker settings", -1)]),
					U("label", cc, [t[34] ||= G("Worker name", -1), R(U("input", {
						"onUpdate:modelValue": t[4] ||= (e) => c.value = e,
						maxlength: "64",
						disabled: r.value.running || s.value,
						onInput: t[5] ||= (e) => l.value = !0
					}, null, 40, lc), [[Qo, c.value]])]),
					t[35] ||= U("div", { class: "community-field" }, [
						U("span", null, "Voice generation"),
						U("strong", null, "Qwen + Pocket + Piper"),
						U("small", { class: "muted" }, "The same TTS setup is required for V11 community words on every trainer.")
					], -1),
					t[36] ||= U("p", { class: "muted" }, "50,000 samples per word with 50% child, 10% teen, and 40% adult voices. Finished models go to V11.", -1),
					U("div", uc, [U("button", {
						type: "button",
						disabled: !l.value || s.value || r.value.running,
						onClick: t[6] ||= (e) => E("settings", { worker_name: c.value })
					}, "Save settings", 8, dc), U("button", {
						type: "button",
						onClick: t[7] ||= (e) => n("pocket")
					}, "Pocket setup")])
				])]),
				U("section", fc, [
					U("div", null, [
						t[37] ||= U("span", { class: "eyebrow" }, "Worker activity", -1),
						U("h3", null, N(r.value.active ? `Training “${r.value.active.phrase}”` : y.value), 1),
						U("p", pc, N(r.value.message), 1),
						r.value.progress?.label ? (V(), H("p", mc, [G(N(r.value.progress.label), 1), x.value === null ? K("", !0) : (V(), H(B, { key: 0 }, [G(" · " + N(x.value.toFixed(1)) + "%", 1)], 64))])) : K("", !0),
						r.value.running ? (V(), H("progress", {
							key: 1,
							value: x.value === null ? void 0 : x.value,
							max: "100",
							"aria-label": "Current community training stage"
						}, null, 8, hc)) : K("", !0)
					]),
					U("div", gc, [
						!r.value.config.enabled && !r.value.running ? (V(), H("button", {
							key: 0,
							type: "button",
							class: "primary",
							disabled: s.value || r.value.auth.busy,
							onClick: D
						}, "Enable worker", 8, _c)) : K("", !0),
						r.value.config.enabled ? (V(), H("button", {
							key: 1,
							type: "button",
							disabled: s.value,
							onClick: t[8] ||= (e) => E("pause")
						}, N(r.value.running ? "Pause after current job" : "Pause worker"), 9, vc)) : K("", !0),
						r.value.running ? (V(), H("button", {
							key: 2,
							type: "button",
							class: "danger",
							disabled: s.value,
							onClick: t[9] ||= (e) => E("stop")
						}, "Stop now", 8, yc)) : K("", !0),
						U("button", {
							type: "button",
							onClick: t[10] ||= (e) => f.value = !0
						}, "View worker log")
					]),
					t[38] ||= U("small", null, "Continues while this app’s server is running, even when the browser tab closes. An enabled worker resumes after the trainer restarts.", -1)
				]),
				U("section", bc, [
					U("div", xc, [t[40] ||= U("div", null, [U("h3", null, "Community storage"), U("p", null, "The worker clears a job’s local files after publishing the models and closing its GitHub request.")], -1), U("button", {
						type: "button",
						disabled: s.value || r.value.config.enabled || r.value.running,
						onClick: te
					}, [W(J, { name: "trash" }), t[39] ||= G("Clean up job data", -1)], 8, Sc)]),
					t[41] ||= U("p", { class: "muted" }, "Reusable downloads, your contribution history, and personal wake words are kept.", -1),
					r.value.config.enabled || r.value.running ? (V(), H("p", Cc, "Pause the worker to review and clean up older job data.")) : K("", !0)
				]),
				U("section", wc, [
					t[42] ||= U("h3", null, "Recent contributions", -1),
					t[43] ||= U("p", { class: "muted" }, "Words successfully trained and published by this trainer.", -1),
					r.value.recent.length ? (V(), H("div", Tc, [(V(!0), H(B, null, z(r.value.recent, (e) => (V(), H("a", {
						key: e.issue,
						href: `https://github.com/TaterTotterson/Tater-Wake-Words/issues/${e.issue}`,
						target: "_blank",
						rel: "noopener noreferrer"
					}, [U("span", null, [U("strong", null, N(e.phrase), 1), U("small", null, "#" + N(e.issue) + " · " + N(e.account), 1)]), U("span", null, [G(N(C(e.finished_at)), 1), W(J, { name: "external" })])], 8, Ec))), 128))])) : (V(), H("p", Dc, "Your first completed word will appear here."))
				])
			], 64)) : (V(), H("div", Hs, "Loading community worker…")),
			U("dialog", {
				ref_key: "cleanupDialog",
				ref: p,
				class: "community-dialog",
				"aria-labelledby": "community-cleanup-title",
				onClose: t[14] ||= (e) => d.value = !1,
				onCancel: t[15] ||= (e) => d.value = !1
			}, [r.value ? (V(), H(B, { key: 0 }, [
				t[44] ||= U("h3", { id: "community-cleanup-title" }, "Reclaim community job space", -1),
				U("p", null, "Remove data for " + N(r.value.storage.completed_jobs) + " published jobs. Your contribution count and reusable downloads stay.", 1),
				r.value.storage.unfinished_jobs ? (V(), H("label", Oc, [R(U("input", {
					"onUpdate:modelValue": t[11] ||= (e) => u.value = e,
					type: "checkbox"
				}, null, 512), [[$o, u.value]]), G("Also discard " + N(r.value.storage.unfinished_jobs) + " unfinished jobs (" + N(S(r.value.storage.unfinished_bytes)) + ")", 1)])) : K("", !0),
				u.value ? (V(), H("p", kc, "Discarded jobs will need to generate their training data again. Any catalog upload waiting for recovery is kept.")) : K("", !0),
				U("strong", Ac, N(S(b.value)) + " to reclaim", 1),
				U("div", jc, [U("button", {
					type: "button",
					disabled: s.value,
					onClick: t[12] ||= (e) => d.value = !1
				}, "Cancel", 8, Mc), U("button", {
					type: "button",
					class: "primary",
					disabled: s.value,
					onClick: t[13] ||= (e) => E("cleanup", { include_unfinished: u.value })
				}, N(s.value ? "Cleaning…" : "Reclaim space"), 9, Nc)])
			], 64)) : K("", !0)], 544),
			U("dialog", {
				ref_key: "logDialog",
				ref: m,
				class: "community-dialog community-log-dialog",
				"aria-labelledby": "community-log-title",
				onClose: t[17] ||= (e) => f.value = !1,
				onCancel: t[18] ||= (e) => f.value = !1
			}, [U("div", Pc, [t[45] ||= U("h3", { id: "community-log-title" }, "Community worker log", -1), U("button", {
				type: "button",
				onClick: t[16] ||= (e) => f.value = !1
			}, "Close")]), U("pre", null, N(r.value?.logs.join("\n") || "No community output yet."), 1)], 544)
		]));
	}
}), Ic = (e, t) => {
	let n = e.__vccOpts || e;
	for (let [e, r] of t) n[e] = r;
	return n;
}, Lc = /*#__PURE__*/ Ic(Fc, [["__scopeId", "data-v-a4b5e079"]]), Rc = {
	key: 0,
	class: "pocket-card",
	"aria-label": "Pocket voice setup"
}, zc = { class: "pocket-description" }, Bc = { class: "row" }, Vc = { class: "row pocket-actions" }, Hc = { class: "pocket-steps" }, Uc = ["disabled"], Wc = {
	key: 0,
	class: "pocket-authorization"
}, Gc = ["href"], Kc = { key: 0 }, qc = { class: "pocket-code" }, Jc = ["disabled"], Yc = {
	class: "pocket-result",
	role: "status",
	"aria-live": "polite"
}, Xc = { key: 0 }, Zc = { key: 1 }, Qc = {
	key: 2,
	"aria-label": "Preparing Pocket voice cloning"
}, $c = ["disabled"], el = "https://huggingface.co/kyutai/pocket-tts", tl = /*#__PURE__*/ Ic(/* @__PURE__ */ fr({
	__name: "PocketSetupCard",
	props: {
		language: {},
		open: { type: Boolean },
		showBanner: { type: Boolean }
	},
	emits: ["update:open"],
	setup(e, { emit: t }) {
		let n = e, r = t, i = /* @__PURE__ */ I({
			stage: "not_ready",
			ready: !1,
			busy: !1
		}), a = /* @__PURE__ */ I(null), o = /* @__PURE__ */ I(!1), s = /* @__PURE__ */ I(!1), c = /* @__PURE__ */ I(""), l = /* @__PURE__ */ I(!1), u, d = !1;
		function f(e) {
			return `/api/pocket/${e}?language=${encodeURIComponent(n.language)}`;
		}
		async function p() {
			let e = n.language;
			try {
				let t = await vs(f("status"));
				!d && e === n.language && (i.value = t, o.value = !0, c.value = "");
			} catch (e) {
				d || (c.value = e instanceof Error ? e.message : "Pocket status is unavailable.");
			}
		}
		async function m(e) {
			s.value = !0, c.value = "", e === "connect" && (l.value = !1);
			try {
				i.value = await ys(f(e));
			} catch (e) {
				c.value = e instanceof Error ? e.message : "Pocket setup could not start.";
			} finally {
				s.value = !1;
			}
		}
		async function h() {
			try {
				await navigator.clipboard.writeText(i.value.user_code || ""), l.value = !0;
			} catch {
				c.value = "Select the sign-in code above and copy it to Hugging Face.";
			}
		}
		return Nn(() => n.open, async (e) => {
			await hn(), e && !a.value?.open ? (a.value?.showModal(), p()) : e || a.value?.close();
		}), Nn(() => n.language, () => {
			o.value = !1, c.value = "", p();
		}), Dr(() => {
			p(), u = setInterval(() => {
				p();
			}, 2e3), n.open && a.value?.showModal();
		}), Ar(() => {
			d = !0, u && clearInterval(u);
		}), (t, n) => (V(), H(B, null, [e.showBanner && o.value && !i.value.ready ? (V(), H("section", Rc, [U("div", zc, [U("div", Bc, [n[9] ||= U("strong", null, "Pocket voice agreement", -1), U("span", { class: M(["pill", i.value.ready ? "success" : "warning"]) }, N(i.value.ready ? "Ready on this trainer" : i.value.busy ? "Setup in progress" : "One-time setup required"), 3)]), U("p", null, N(i.value.ready ? "Pocket’s cloning model is downloaded and ready for your training." : "To include Pocket’s cloned voices, accept its agreement and connect your Hugging Face account."), 1)]), U("div", Vc, [U("a", {
			class: M(["button", i.value.ready ? "" : "primary"]),
			href: el,
			target: "_blank",
			rel: "noopener noreferrer",
			onClick: n[0] ||= (e) => r("update:open", !0)
		}, [W(J, { name: "external" }), n[10] ||= G("Open Pocket agreement", -1)], 2), U("button", {
			type: "button",
			onClick: n[1] ||= (e) => r("update:open", !0)
		}, N(i.value.ready ? "Pocket setup" : i.value.busy ? "View setup" : "Connect and download"), 1)])])) : K("", !0), U("dialog", {
			ref_key: "dialog",
			ref: a,
			class: "pocket-dialog",
			"aria-labelledby": "pocket-setup-title",
			onClose: n[7] ||= (e) => r("update:open", !1),
			onCancel: n[8] ||= (e) => r("update:open", !1)
		}, [
			U("header", null, [n[11] ||= U("div", null, [U("span", { class: "eyebrow" }, "One-time voice setup"), U("h2", { id: "pocket-setup-title" }, "Set up Pocket voices")], -1), U("button", {
				type: "button",
				onClick: n[2] ||= (e) => r("update:open", !1)
			}, "Close")]),
			n[24] ||= U("p", null, "The trainer handles sign-in and downloads. Approve the agreement and sign-in on Hugging Face’s website. You won’t need Terminal commands or access tokens.", -1),
			U("ol", Hc, [
				U("li", null, [
					n[13] ||= U("strong", null, "Accept Pocket’s agreement", -1),
					n[14] ||= U("p", null, [
						G("Sign in to Hugging Face and accept the conditions for "),
						U("b", null, "kyutai/pocket-tts"),
						G(".")
					], -1),
					U("a", {
						class: "button",
						href: el,
						target: "_blank",
						rel: "noopener noreferrer"
					}, [W(J, { name: "external" }), n[12] ||= G("Open Pocket agreement", -1)])
				]),
				U("li", null, [
					n[19] ||= U("strong", null, "Connect your account", -1),
					n[20] ||= U("p", null, "Use the same account that accepted the agreement.", -1),
					U("button", {
						type: "button",
						disabled: i.value.busy || s.value || i.value.local_access === !1,
						onClick: n[3] ||= (e) => m("connect")
					}, "Connect Hugging Face", 8, Uc),
					i.value.stage === "waiting" && i.value.verification_url ? (V(), H("div", Wc, [
						U("a", {
							class: "button primary",
							href: i.value.verification_url,
							target: "_blank",
							rel: "noopener noreferrer"
						}, [W(J, { name: "external" }), n[15] ||= G("Open secure sign-in", -1)], 8, Gc),
						i.value.user_code ? (V(), H("p", Kc, [
							n[16] ||= G("If asked for a code, enter ", -1),
							U("strong", qc, N(i.value.user_code), 1),
							n[17] ||= G(". ", -1),
							U("button", {
								type: "button",
								onClick: h
							}, [W(J, { name: "copy" }), G(N(l.value ? "Copied" : "Copy sign-in code"), 1)])
						])) : K("", !0),
						n[18] ||= U("small", null, "Return here after approving. The download starts automatically.", -1)
					])) : K("", !0)
				]),
				U("li", null, [
					n[22] ||= U("strong", null, "Download and verify", -1),
					n[23] ||= U("p", null, "Already connected, or just accepted the agreement? Check access and download the cloning model. Matching downloads are reused.", -1),
					U("button", {
						type: "button",
						disabled: i.value.busy || s.value || i.value.local_access === !1,
						onClick: n[4] ||= (e) => m("check")
					}, [W(J, { name: "download" }), n[21] ||= G("Check and download", -1)], 8, Jc)
				])
			]),
			U("div", Yc, [
				i.value.ready ? (V(), H("strong", Xc, "✓ Pocket voice cloning is ready")) : K("", !0),
				U("p", null, N(c.value || i.value.message || "Accept the agreement, then connect your account."), 1),
				i.value.account ? (V(), H("small", Zc, "Connected as " + N(i.value.account), 1)) : K("", !0),
				i.value.busy && i.value.stage !== "waiting" ? (V(), H("progress", Qc)) : K("", !0)
			]),
			U("footer", null, [i.value.busy && i.value.local_access !== !1 ? (V(), H("button", {
				key: 0,
				type: "button",
				class: "danger",
				disabled: s.value,
				onClick: n[5] ||= (e) => m("cancel")
			}, "Cancel setup", 8, $c)) : K("", !0), U("button", {
				type: "button",
				class: M(i.value.ready ? "primary" : ""),
				onClick: n[6] ||= (e) => r("update:open", !1)
			}, N(i.value.ready ? "Done" : "Close"), 3)])
		], 544)], 64));
	}
}), [["__scopeId", "data-v-c7e291d7"]]);
//#endregion
//#region src/liveUpdates.ts
function nl(e, t = window, n = document) {
	let r = null, i = 0, a = !0, o = !1, s = !1, c = !1, l = 0, u = "", d = 0;
	function f() {
		t.clearTimeout(i), !a && n.visibilityState !== "hidden" && (i = t.setTimeout(() => void p(), 1500));
	}
	async function p() {
		if (a || n.visibilityState === "hidden" || s) return;
		t.clearTimeout(i), o && Date.now() - d > 2e4 && (h(), e.state("reconnecting")), g();
		let r = c || Date.now() - l >= 5e3;
		if (c = !1, o && !r) {
			f();
			return;
		}
		s = !0;
		try {
			await e.synchronize({
				status: !o,
				panels: r
			}), r && (l = Date.now());
		} catch {} finally {
			s = !1, c && !a ? p() : f();
		}
	}
	function m() {
		c = !0, p();
	}
	function h() {
		r?.close(), r = null, o = !1, t.clearTimeout(i);
	}
	function g() {
		if (r || a || n.visibilityState === "hidden") return;
		if (typeof t.EventSource != "function") {
			e.state("polling");
			return;
		}
		e.state("connecting");
		let i;
		try {
			i = new t.EventSource("/api/events");
		} catch {
			e.state("polling");
			return;
		}
		r = i, i.onopen = () => {
			r === i && (o = !0, d = Date.now(), e.state("live"), m());
		}, i.addEventListener("trainer", (t) => {
			if (!(r !== i || a)) try {
				let n = JSON.parse(t.data);
				if (!n.training || typeof n.revision != "string") return;
				d = Date.now(), e.training(n.training), u !== n.revision && (u = n.revision, m());
			} catch {}
		}), i.addEventListener("heartbeat", () => {
			r === i && (d = Date.now());
		}), i.onerror = () => {
			r === i && (o = !1, e.state("reconnecting"), i.readyState === 2 && (i.close(), r = null), m());
		};
	}
	function _() {
		if (!a) {
			if (n.visibilityState === "hidden") {
				h(), e.state("paused");
				return;
			}
			g(), m();
		}
	}
	return {
		refresh: m,
		start() {
			a && (a = !1, n.addEventListener("visibilitychange", _), t.addEventListener("focus", _), t.addEventListener("online", _), _());
		},
		stop() {
			a = !0, c = !1, h(), n.removeEventListener("visibilitychange", _), t.removeEventListener("focus", _), t.removeEventListener("online", _);
		}
	};
}
//#endregion
//#region src/trainerStore.ts
var rl = () => ({
	running: !1,
	exit_code: null,
	log_lines: [],
	progress: null
}), il = () => ({
	personal: [],
	negative: [],
	personal_count: 0,
	negative_count: 0
}), al = () => ({
	items: [],
	captured_count: 0,
	personal_count: 0,
	negative_count: 0
}), ol = () => ({
	items: [],
	total_size_bytes: 0,
	total_file_count: 0
}), sl = () => ({
	enabled: !1,
	wake_phrase: "",
	language: "en",
	english_accent: "mixed",
	stt_engine: "faster_whisper",
	minimum_transcript_chars: 2,
	delete_confirmed_wakes: !1,
	promote_close_misses: !1,
	schedule_hours: 24,
	minimum_new_negatives: 3,
	advertised_base_url: "",
	tater_url: "http://127.0.0.1:8501",
	notify_satellites: !0,
	train_microwakeword: !0,
	train_openwakeword: !1,
	train_nanowakeword_cnn: !1,
	train_nanowakeword_gru: !1,
	generated_negative_phrases: ""
}), Y = /* @__PURE__ */ Nt({
	activeView: "home",
	selectedWord: "",
	wizardStep: 0,
	wizardRetrain: !1,
	trainingStages: [],
	trainingTargets: [],
	initialized: !1,
	liveState: "connecting",
	busy: /* @__PURE__ */ new Set(),
	phrase: "",
	language: "en",
	englishAccent: "mixed",
	ttsMode: "hybrid",
	pocketSetupOpen: !1,
	trainMicroWakeWord: !0,
	trainOpenWakeWord: !1,
	trainNanoWakeWordCnn: !1,
	trainNanoWakeWordGru: !1,
	generatedNegativePhrases: "",
	languages: [{
		code: "en",
		label: "English (en)",
		engines: ["qwen3", "pocket"]
	}],
	englishAccents: [
		{
			code: "mixed",
			label: "Mixed English"
		},
		{
			code: "australian",
			label: "Australian"
		},
		{
			code: "american",
			label: "American"
		},
		{
			code: "british",
			label: "British"
		},
		{
			code: "canadian",
			label: "Canadian"
		},
		{
			code: "irish",
			label: "Irish"
		},
		{
			code: "scottish",
			label: "Scottish"
		},
		{
			code: "new_zealand",
			label: "New Zealand"
		},
		{
			code: "indian",
			label: "Indian"
		},
		{
			code: "south_african",
			label: "South African"
		}
	],
	session: {},
	samples: il(),
	captured: al(),
	training: rl(),
	trainingOverview: null,
	auto: {},
	autoForm: sl(),
	wakeWords: [],
	wakeWordLibrary: [],
	libraryLoaded: !1,
	modelHistory: [],
	managedData: ol(),
	selectedFiles: [],
	sampleBucket: "personal",
	samplePage: {
		personal: 0,
		negative: 0
	},
	uploadProgress: 0,
	uploadLabel: "No upload in progress",
	uploadDetail: "Choose files and upload when you are ready.",
	consoleOpen: !1,
	taterLinkOpen: !1,
	trimItem: null,
	trimBucket: "personal",
	toast: {
		message: "",
		tone: "success",
		serial: 0
	}
});
window.__wakeWordTrainerMac?.dataFolderPicker && window.webkit?.messageHandlers?.wakeWordTrainerStorage;
var cl = null, ll = sl(), ul = /* @__PURE__ */ new Map(), dl = /* @__PURE__ */ new Map(), fl = 0, pl = q(() => Number(Y.samples.personal_count ?? Y.session.takes_received ?? 0)), ml = q(() => Number(Y.samples.negative_count ?? Y.captured.negative_count ?? 0)), hl = q(() => Y.languages.find((e) => e.code === Y.language) || Y.languages[0]), gl = q(() => {
	let e = hl.value?.engines?.length ? hl.value.engines : ["qwen3", "pocket"], t = Y.ttsMode === "piper" ? e.filter((e) => e === "piper") : Y.ttsMode === "hybrid" ? e : e.filter((e) => e === "piper" || e === "pocket"), n = {
		qwen3: "Qwen3",
		pocket: "Pocket TTS",
		piper: "Piper"
	}, r = Y.ttsMode === "piper" ? "Legacy" : Y.ttsMode === "piper_pocket" ? "Lightweight cloning" : xl(hl.value?.quality || "experimental");
	return `${t.map((e) => n[e] || e).join(" + ") || "Unavailable"} · ${r}`;
}), _l = q(() => !!(Y.training.running || Y.training.exit_code !== null || Y.training.log_lines?.length)), vl = q(() => Y.samples[Y.sampleBucket] || []), yl = q(() => !!Y.auto.trainer_link?.linked), bl = q(() => {
	let e = Y.auto.stt_engines;
	return Array.isArray(e) && e.length ? e : [{
		id: "faster_whisper",
		label: "Faster Whisper"
	}, {
		id: "parakeet_onnx",
		label: "Parakeet ONNX"
	}];
});
function xl(e) {
	return String(e || "").replaceAll("_", " ").replace(/\b\w/g, (e) => e.toUpperCase());
}
function X(e) {
	return e ? Y.busy.has(e) : Y.busy.size > 0;
}
function Z(e, t) {
	t ? Y.busy.add(e) : Y.busy.delete(e);
}
function Q(e, t = "success") {
	Y.toast = {
		message: String(e || ""),
		tone: t,
		serial: Y.toast.serial + 1
	};
}
function $(e, t) {
	Q(e instanceof Error ? e.message : t, "error");
}
function Sl(e) {
	Y.training = e;
	let t = e.progress;
	if (t?.stage) {
		let n = Y.trainingStages.at(-1);
		!n || n.stage !== t.stage ? (n && n.status === "running" && (n.status = t.status === "failed" ? "failed" : "complete"), Y.trainingStages.push({
			stage: t.stage,
			label: t.label,
			status: t.status || (e.running ? "running" : e.exit_code === 0 ? "complete" : "failed")
		}), Y.trainingStages.length > 40 && Y.trainingStages.shift()) : (n.label = t.label, n.status = t.status || (e.running ? "running" : e.exit_code === 0 ? "complete" : "failed"));
	}
}
function Cl(e, t = !0, n = !0) {
	let r = Y.session;
	Y.session = e || {}, Array.isArray(e.available_languages) && e.available_languages.length && (Y.languages = e.available_languages), Array.isArray(e.available_english_accents) && e.available_english_accents.length && (Y.englishAccents = e.available_english_accents), e.raw_phrase && (t || Y.phrase === (r.raw_phrase || "")) && (Y.phrase = e.raw_phrase), e.language && (t || Y.language === (r.language || "en")) && (Y.language = e.language), e.english_accent && (t || Y.englishAccent === (r.english_accent || "mixed")) && (Y.englishAccent = e.english_accent), e.tts_mode && (t || Y.ttsMode === (r.tts_mode || "hybrid")) && (Y.ttsMode = e.tts_mode === "modern" ? "piper_pocket" : e.tts_mode), t && n && e.training && Sl(e.training);
}
async function wl(e = !0) {
	let t = await vs("/api/session");
	return Cl(t, e, !cl), t;
}
async function Tl() {
	if (!Y.phrase.trim()) {
		Q("Enter a wake phrase first.", "warning");
		return;
	}
	Z("session", !0);
	try {
		let e = await ys("/api/start_session", {
			phrase: Y.phrase.trim(),
			language: Y.language,
			english_accent: Y.englishAccent,
			tts_mode: Y.ttsMode
		});
		Cl(e), await Gl(!0), Q(`Session ${e.safe_word || "started"} is ready.`);
	} catch (e) {
		$(e, "Session failed to start.");
	} finally {
		Z("session", !1);
	}
}
async function El() {
	let e = !!Y.training.running;
	if (!(e && !window.confirm("Training is running. Stop training cleanly and end this session?"))) {
		Z("session", !0);
		try {
			Cl(await ys("/api/stop_session")), Q(e ? "Training stopped cleanly and the session ended." : "Session ended. You can edit the wake phrase now.");
		} catch (t) {
			e && hu(), $(t, "Session could not be stopped.");
		} finally {
			Z("session", !1);
		}
	}
}
function Dl() {
	if (!Y.phrase.trim() || !("speechSynthesis" in window)) return;
	let e = new SpeechSynthesisUtterance(Y.phrase.trim());
	e.lang = Y.language, window.speechSynthesis.cancel(), window.speechSynthesis.speak(e);
}
function Ol() {
	let e = hl.value?.engines || [], t = e.some((e) => e !== "piper"), n = e.includes("piper");
	Y.ttsMode === "modern" && (Y.ttsMode = "piper_pocket"), Y.ttsMode === "piper_pocket" && !e.includes("pocket") && (Y.ttsMode = n ? "piper" : "hybrid"), Y.ttsMode === "hybrid" && !t && n && (Y.ttsMode = "piper"), Y.ttsMode === "piper" && !n && (Y.ttsMode = "hybrid"), (Y.language !== "en" || Y.ttsMode === "piper") && (Y.englishAccent = "mixed");
}
async function kl(e = !1) {
	e || Z("samples", !0);
	try {
		let e = await vs("/api/samples");
		Y.samples = {
			...il(),
			...e
		};
		for (let e of ["personal", "negative"]) {
			let t = Math.max(0, Math.ceil((Y.samples[e]?.length || 0) / 50) - 1);
			Y.samplePage[e] = Math.min(Y.samplePage[e], t);
		}
		return e;
	} finally {
		e || Z("samples", !1);
	}
}
async function Al(e = !1) {
	e || Z("captured", !0);
	try {
		let e = await vs("/api/captured_audio"), t = new Map(Y.captured.items.map((e) => [`${e.capture_scope || ""}/${e.saved_as}`, e])), n = /* @__PURE__ */ new Map();
		for (let r of e.items || []) {
			let e = `${r.capture_scope || ""}/${r.saved_as}`, i = t.get(e);
			n.set(e, r.review_wake_word), i && ul.has(e) && i.review_wake_word !== ul.get(e) && (r.review_wake_word = i.review_wake_word);
		}
		return ul.clear(), n.forEach((e, t) => ul.set(t, e)), Y.captured = {
			...al(),
			...e
		}, e;
	} finally {
		e || Z("captured", !1);
	}
}
function jl(e) {
	let t = e.target;
	Y.selectedFiles = Array.from(t.files || []);
}
function Ml(e, t, n) {
	return new Promise((r, i) => {
		let a = new XMLHttpRequest(), o = new FormData();
		o.append("file", e, e.name), a.open("POST", "/api/upload_personal_sample"), a.responseType = "json", a.upload.onprogress = (r) => {
			r.lengthComputable && (Y.uploadProgress = Math.round((t + r.loaded / r.total) / n * 100), Y.uploadLabel = `Uploading ${e.name} (${t + 1}/${n})`, Y.uploadDetail = "Sending and normalizing the recording.");
		}, a.onload = () => {
			let t = a.response || {};
			a.status >= 200 && a.status < 300 ? r(t) : i(Error(t.error || `Upload failed for ${e.name}`));
		}, a.onerror = () => i(/* @__PURE__ */ Error(`Upload failed for ${e.name}`)), a.send(o);
	});
}
async function Nl(e) {
	if (!Y.session.safe_word) {
		Q("Start a trainer session before uploading samples.", "warning");
		return;
	}
	if (Y.selectedFiles.length) {
		Z("upload", !0);
		try {
			let t = [...Y.selectedFiles];
			for (let e = 0; e < t.length; e += 1) await Ml(t[e], e, t.length);
			Y.uploadProgress = 100, Y.uploadLabel = "Upload complete", Y.uploadDetail = `${t.length} sample${t.length === 1 ? "" : "s"} saved in the required training format.`, Y.selectedFiles = [], e && (e.value = ""), await Promise.all([wl(), kl(!0)]), Q("Personal samples uploaded.");
		} catch (e) {
			Y.uploadProgress = 0, $(e, "Sample upload failed.");
		} finally {
			Z("upload", !1);
		}
	}
}
async function Pl(e, t) {
	if (t === "discard" && !window.confirm(`Discard ${e.saved_as} from the captured-audio inbox?`)) return;
	let n = String(e.capture_scope || "").trim(), r = String(e.review_wake_word || e.dataset_wake_word || "").trim();
	if (t !== "discard" && !r) {
		Q("Choose the saved wake word this clip should train first.", "warning");
		return;
	}
	let i = new URLSearchParams();
	n && i.set("capture_word", n), t !== "discard" && i.set("target_word", r), Z("review", !0);
	try {
		await ys(`/api/captured_audio/${encodeURIComponent(e.saved_as)}/${t}?${i.toString()}`), await Promise.all([
			wl(),
			Al(!0),
			kl(!0)
		]), Q(t === "approve_personal" ? `Clip added to ${r} positives.` : t === "mark_negative" ? `Clip added to ${r} negatives.` : "Clip discarded.");
	} catch (e) {
		$(e, "Review action failed.");
	} finally {
		Z("review", !1);
	}
}
async function Fl(e, t) {
	if (window.confirm(`Remove ${e.saved_as} from ${t} samples?`)) {
		Z("review", !0);
		try {
			await _s(`/api/samples/${t}/${encodeURIComponent(e.saved_as)}`, { method: "DELETE" }), await kl(!0), Q("Sample removed.");
		} catch (e) {
			$(e, "Sample removal failed.");
		} finally {
			Z("review", !1);
		}
	}
}
async function Il(e, t) {
	if (!window.confirm(`Revert ${e.saved_as} to its pre-trim version?`)) return;
	let n = new FormData();
	n.append("bucket", t), n.append("file_name", e.saved_as), Z("review", !0);
	try {
		await _s("/api/samples/revert", {
			method: "POST",
			body: n
		}), await kl(!0), Q("Original sample restored.");
	} catch (e) {
		$(e, "Sample revert failed.");
	} finally {
		Z("review", !1);
	}
}
async function Ll(e) {
	let t = e === "personal" ? pl.value : ml.value;
	if (!(!t || !window.confirm(`Clear ${t} ${e} sample${t === 1 ? "" : "s"}?`))) {
		Z("review", !0);
		try {
			await ys(e === "personal" ? "/api/reset_recordings" : "/api/reset_negative_samples"), await Promise.all([
				wl(),
				kl(!0),
				Al(!0)
			]), Q(`${xl(e)} samples cleared.`);
		} catch (e) {
			$(e, "Samples could not be cleared.");
		} finally {
			Z("review", !1);
		}
	}
}
function Rl(e, t) {
	Y.auto = e || {};
	let n = {
		...sl(),
		...e.config || {}
	};
	Array.isArray(e.config?.generated_negative_phrases) && (n.generated_negative_phrases = e.config.generated_negative_phrases.join("\n")), n.wake_phrase ||= Y.session.raw_phrase || "", n.language ||= Y.session.language || "en", n.english_accent ||= Y.session.english_accent || "mixed", String(n.language).toLowerCase().startsWith("en") || (n.english_accent = "mixed");
	for (let e of Object.keys(n)) (t || Y.autoForm[e] === ll[e]) && Object.assign(Y.autoForm, { [e]: n[e] });
	ll = { ...n };
}
async function zl(e = !1) {
	let t = await vs("/api/auto_train");
	return Rl(t, e), t;
}
async function Bl() {
	if (ou(!0)) {
		if (![
			Y.autoForm.train_microwakeword,
			Y.autoForm.train_openwakeword,
			Y.autoForm.train_nanowakeword_cnn,
			Y.autoForm.train_nanowakeword_gru
		].some(Boolean)) {
			Q("Select at least one model for Auto Training.", "warning");
			return;
		}
		Z("auto", !0);
		try {
			let e = await bs("/api/auto_train", Y.autoForm);
			Rl(e, !0), Q(e.config?.enabled ? "Auto Training saved and enabled." : "Auto Training saved.");
		} catch (e) {
			$(e, "Auto Training settings failed to save.");
		} finally {
			Z("auto", !1);
		}
	}
}
async function Vl(e) {
	Z("auto", !0);
	try {
		let t = await ys("/api/auto_train/action", { action: e });
		if (Rl(t, !1), e === "train_now") {
			Y.trainingStages = [];
			let e = Y.auto.config || Y.autoForm;
			Y.trainingTargets = [
				...e.train_microwakeword ? ["MicroWakeWord"] : [],
				...e.train_openwakeword ? ["openWakeWord"] : [],
				...e.train_nanowakeword_cnn ? ["NanoWakeWord CNN"] : [],
				...e.train_nanowakeword_gru ? ["NanoWakeWord GRU"] : []
			], Y.training = {
				...rl(),
				running: !0
			}, Y.activeView = "training", hu();
		}
		Q(e === "review_now" ? `${Number(t.queued || 0)} clips queued for review.` : e === "train_now" ? "Training started." : "Wake word published.");
	} catch (e) {
		$(e, "Auto Training action failed.");
	} finally {
		Z("auto", !1);
	}
}
async function Hl(e, t) {
	Z("link", !0);
	try {
		return await ys("/api/tater_link/claim", {
			tater_url: e.trim(),
			pairing_code: t.trim()
		}), Y.autoForm.tater_url = e.trim(), await zl(!1), Q("Trainer linked securely to Tater."), !0;
	} catch (e) {
		return $(e, "Tater link failed."), !1;
	} finally {
		Z("link", !1);
	}
}
async function Ul() {
	if (window.confirm("Unlink this trainer from Tater?")) {
		Z("auto", !0);
		try {
			await ys("/api/tater_link/unlink"), await zl(!1), Q("Trainer unlinked from Tater.", "warning");
		} catch (e) {
			$(e, "Tater unlink failed.");
		} finally {
			Z("auto", !1);
		}
	}
}
async function Wl(e = !1) {
	e || Z("firmware", !0);
	try {
		let e = await vs("/api/trained_wake_words/catalog");
		Y.wakeWords = Array.isArray(e.wake_words) ? e.wake_words : [];
	} finally {
		e || Z("firmware", !1);
	}
}
async function Gl(e = !1, t = !1) {
	e || Z("library", !0);
	try {
		let e = await vs(`/api/wake_word_library${t ? "?include_usage=false" : ""}`), n = new Map(Y.wakeWordLibrary.map((e) => [e.safe_word, e]));
		Y.wakeWordLibrary = Array.isArray(e.words) ? e.words.map((e) => ({
			...n.get(e.safe_word),
			...e
		})) : [], Y.libraryLoaded = !0, Y.modelHistory = (await Promise.all(Y.wakeWordLibrary.map(async (e) => {
			let n = JSON.stringify([
				e.run_count,
				e.published_run_id,
				e.latest_run
			]);
			if (t && dl.get(e.safe_word) === n) return Y.modelHistory.filter((t) => t.safe_word === e.safe_word);
			try {
				let t = await vs(`/api/wake_word_library/${encodeURIComponent(e.safe_word)}/history`);
				return dl.set(e.safe_word, n), Array.isArray(t.runs) ? t.runs : [];
			} catch {
				return Y.modelHistory.filter((t) => t.safe_word === e.safe_word);
			}
		}))).flat().sort((e, t) => String(t.completed_at || "").localeCompare(String(e.completed_at || "")));
	} finally {
		e || Z("library", !1);
	}
}
async function Kl(e) {
	if (Y.session.safe_word && Y.session.safe_word !== e.safe_word) {
		Q("Stop the current session before switching saved wake words.", "warning");
		return;
	}
	if (Y.session.safe_word === e.safe_word) {
		Q(`${e.phrase} is already active.`);
		return;
	}
	Y.phrase = e.phrase, e.language && (Y.language = e.language), e.english_accent && (Y.englishAccent = e.english_accent), e.tts_mode && (Y.ttsMode = e.tts_mode === "modern" ? "piper_pocket" : e.tts_mode), Ol(), await Tl(), await Promise.all([kl(!0), Gl(!0)]);
}
async function ql(e, t) {
	if (Y.training.running) {
		Q("Wait for training to finish before changing the published version.", "warning");
		return;
	}
	Z("version-publish", !0);
	try {
		await ys(`/api/wake_word_library/${encodeURIComponent(e.safe_word)}/runs/${encodeURIComponent(t.run_id)}/publish`), await Promise.all([Wl(!0), Gl(!0)]), Q(`Version ${t.version || t.run_id} is now current for ${e.phrase}. Publish through Tater when you want satellites to use it.`);
	} catch (e) {
		$(e, "The published version could not be changed.");
	} finally {
		Z("version-publish", !1);
	}
}
async function Jl(e, t) {
	if (t.is_current || Y.training.running || X("version-delete") || X("version-publish")) return;
	let n = t.version ? `version ${t.version}` : "this version";
	if (window.confirm(`Delete ${n} of “${e.phrase}”? Its saved results, model files, and version links will be removed.`)) {
		Z("version-delete", !0);
		try {
			let n = await _s(`/api/wake_word_library/${encodeURIComponent(e.safe_word)}/runs/${encodeURIComponent(t.run_id)}`, { method: "DELETE" });
			Y.modelHistory = Y.modelHistory.filter((n) => n.safe_word !== e.safe_word || n.run_id !== t.run_id), dl.delete(e.safe_word), await Promise.allSettled([Gl(!0)]), n.files_removed ? Q("Version deleted.") : Q("Version removed from history. Some files could not be removed from disk.", "warning");
		} catch (e) {
			$(e, "The version could not be deleted.");
		} finally {
			Z("version-delete", !1);
		}
	}
}
async function Yl(e) {
	if (Y.training.running || X("word-delete") || X("version-delete") || X("version-publish")) return;
	let t = window.prompt(`Permanently delete “${e.phrase}” and all its recordings, models, and versions? Type the exact wake phrase to confirm.`);
	if (t !== null) {
		if (t !== e.phrase) {
			Q("Enter the exact wake phrase to confirm deletion.", "warning");
			return;
		}
		Z("word-delete", !0);
		try {
			await _s(`/api/wake_word_library/${encodeURIComponent(e.safe_word)}`, {
				method: "DELETE",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify({ confirmation: t })
			}), Y.wakeWordLibrary = Y.wakeWordLibrary.filter((t) => t.safe_word !== e.safe_word), Y.modelHistory = Y.modelHistory.filter((t) => t.safe_word !== e.safe_word), Y.wakeWords = Y.wakeWords.filter((t) => t.key !== e.safe_word), dl.delete(e.safe_word), Y.selectedWord === e.safe_word && (Y.selectedWord = "", Y.activeView = "firmware");
			let n = e.phrase.trim().toLowerCase().replace(/\s+/g, " "), r = JSON.stringify([n, e.language || Y.language]);
			$l.delete(r), eu.delete(r), nu === r && (nu = "", Y.generatedNegativePhrases = ""), Y.session.safe_word === e.safe_word && (Y.session = {
				...Y.session,
				safe_word: "",
				raw_phrase: ""
			}, Y.phrase = "", Y.samples = il()), await Promise.allSettled([
				Gl(!0),
				Wl(!0),
				wl(!1),
				kl(!0),
				Al(!0),
				zl()
			]), Q(`“${e.phrase}” deleted.`);
		} catch (e) {
			$(e, "The wake word could not be deleted.");
		} finally {
			Z("word-delete", !1);
		}
	}
}
async function Xl(e = !1) {
	e || Z("data", !0);
	try {
		let e = await vs("/api/data");
		return Y.managedData = {
			...ol(),
			...e
		}, fl = Date.now(), e;
	} finally {
		e || Z("data", !1);
	}
}
async function Zl(e) {
	if (!e.file_count) return;
	let t = `${wu(e.size_bytes)} · ${Number(e.file_count).toLocaleString()} file${e.file_count === 1 ? "" : "s"}`, n = e.rebuild_note ? `\n\n${e.rebuild_note}` : "";
	if (window.confirm(`Permanently delete ${e.label} (${t})?${n}\n\nThis cannot be undone.`)) {
		Z("data-delete", !0);
		try {
			let t = await _s(`/api/data/${encodeURIComponent(e.id)}`, { method: "DELETE" });
			Y.managedData = {
				...ol(),
				...t
			}, await Promise.allSettled([
				wl(),
				kl(!0),
				Al(!0),
				Wl(!0)
			]), Q(`${e.label} deleted. ${wu(e.size_bytes)} released.`);
		} catch (t) {
			$(t, `${e.label} could not be deleted.`);
		} finally {
			Z("data-delete", !1);
		}
	}
}
async function Ql(e) {
	try {
		await navigator.clipboard.writeText(e), Q("Wake-word JSON URL copied.");
	} catch (e) {
		$(e, "Clipboard unavailable.");
	}
}
var $l = /* @__PURE__ */ new Map(), eu = /* @__PURE__ */ new Set(), tu = /* @__PURE__ */ new Map(), nu = "";
function ru(e) {
	return e.trim().replace(/\s+/g, " ").slice(0, 120).trimEnd().toLowerCase();
}
function iu(e, t) {
	let n = ru(t);
	return new Set(e.split(/[\n,]+/).map(ru).filter((e) => e && e !== n));
}
function au(e, t) {
	return iu(e, t).size;
}
function ou(e) {
	return au(e ? Y.autoForm.generated_negative_phrases : Y.generatedNegativePhrases, cu(e).phrase) <= 3 || (Q("Choose up to 3 phrases to reject.", "warning"), !1);
}
function su(e) {
	return e.toLowerCase().split(/[-_]/, 1)[0] === "en";
}
function cu(e) {
	let t = (e ? Y.autoForm.wake_phrase : Y.session.raw_phrase || Y.phrase).trim(), n = e ? Y.autoForm.language : Y.session.language || Y.language;
	return {
		phrase: t,
		language: n,
		key: JSON.stringify([t.toLowerCase().replace(/\s+/g, " "), n])
	};
}
async function lu({ scheduled: e = !1, automatic: t = !1 } = {}) {
	let { phrase: n, language: r, key: i } = cu(e);
	if (!e && n && nu !== i && (nu && ($l.set(nu, Y.generatedNegativePhrases), Y.generatedNegativePhrases = $l.get(i) || ""), nu = i), !n || !su(r)) return;
	let a = () => e ? Y.autoForm.generated_negative_phrases : Y.generatedNegativePhrases, o = a();
	if (t && (o.trim() || eu.has(i)) || au(o, n) >= 3) return;
	let s = e ? "suggest-scheduled-rejects" : "suggest-rejects";
	if (!t && X(s)) return;
	t && eu.add(i);
	let c = Symbol();
	tu.set(s, c), Z(s, !0);
	try {
		let { phrases: l } = await vs(`/api/reject_phrase_suggestions?${new URLSearchParams({
			phrase: n,
			language: r
		})}`);
		if (tu.get(s) !== c || cu(e).key !== i) {
			t && eu.delete(i);
			return;
		}
		let u = a();
		if (t && u !== o) return;
		let d = iu(u, n), f = ru(n), p = [];
		for (let e of l) {
			if (d.size >= 3) break;
			let t = ru(e);
			!t || t === f || d.has(t) || (p.push(e), d.add(t));
		}
		if (!p.length) {
			t || Q("No additional sound-alikes were found.");
			return;
		}
		let m = [u.trimEnd(), ...p].filter(Boolean).join("\n");
		e ? Y.autoForm.generated_negative_phrases = m : Y.generatedNegativePhrases = m;
	} catch (e) {
		t ? eu.delete(i) : $(e, "Sound-alike suggestions are unavailable.");
	} finally {
		tu.get(s) === c && (tu.delete(s), Z(s, !1));
	}
}
async function uu() {
	if (ou(!1)) {
		if (![
			Y.trainMicroWakeWord,
			Y.trainOpenWakeWord,
			Y.trainNanoWakeWordCnn,
			Y.trainNanoWakeWordGru
		].some(Boolean)) {
			Q("Select at least one wake-word model to train.", "warning");
			return;
		}
		if (Y.ttsMode !== "piper" && hl.value?.engines?.includes("pocket")) try {
			if (!(await vs(`/api/pocket/status?language=${encodeURIComponent(Y.language)}`)).ready) {
				Y.pocketSetupOpen = !0, Q("Complete the Pocket agreement and voice setup before using Pocket in training.", "warning");
				return;
			}
		} catch (e) {
			$(e, "Pocket setup could not be checked."), Y.pocketSetupOpen = !0;
			return;
		}
		await Promise.all([wl(), kl(!0)]), Y.trainingTargets = [
			...Y.trainMicroWakeWord ? ["MicroWakeWord", "Wake boundary"] : [],
			...Y.trainOpenWakeWord ? ["openWakeWord"] : [],
			...Y.trainNanoWakeWordCnn ? ["NanoWakeWord CNN"] : [],
			...Y.trainNanoWakeWordGru ? ["NanoWakeWord GRU"] : []
		], Z("training-start", !0), Y.trainingStages = [], Y.training = {
			running: !0,
			exit_code: null,
			log_lines: ["Waiting for training output…"]
		}, Y.activeView = "training";
		try {
			await ys("/api/train", {
				allow_no_personal: !0,
				train_microwakeword: Y.trainMicroWakeWord,
				train_openwakeword: Y.trainOpenWakeWord,
				train_nanowakeword_cnn: Y.trainNanoWakeWordCnn,
				train_nanowakeword_gru: Y.trainNanoWakeWordGru,
				generated_negative_phrases: Y.generatedNegativePhrases
			}), hu();
		} catch (e) {
			Y.training = {
				running: !1,
				exit_code: 1,
				log_lines: [e instanceof Error ? e.message : String(e)]
			}, $(e, "Training could not start.");
		} finally {
			Z("training-start", !1);
		}
	}
}
async function du() {
	if (ou(!1)) {
		if (!Y.session.safe_word) {
			Q("Select or start a saved wake word first.", "warning");
			return;
		}
		if (!Y.wakeWordLibrary.find((e) => e.safe_word === Y.session.safe_word)?.boundary_only_ready) {
			Q("Run one full MicroWakeWord training for this word before training its boundary only.", "warning");
			return;
		}
		Y.trainingTargets = ["Wake boundary"], Z("boundary-start", !0), Y.trainingStages = [], Y.training = {
			running: !0,
			exit_code: null,
			log_lines: ["Preparing cached data for boundary-only training…"]
		}, Y.activeView = "training";
		try {
			await ys("/api/train", {
				allow_no_personal: !0,
				train_boundary_only: !0,
				train_microwakeword: !1,
				train_openwakeword: !1,
				train_nanowakeword_cnn: !1,
				train_nanowakeword_gru: !1,
				generated_negative_phrases: Y.generatedNegativePhrases
			}), hu();
		} catch (e) {
			Y.training = {
				running: !1,
				exit_code: 1,
				log_lines: [e instanceof Error ? e.message : String(e)]
			}, $(e, "Boundary training could not start.");
		} finally {
			Z("boundary-start", !1);
		}
	}
}
async function fu(e, t = "") {
	let n = e.toLowerCase();
	Y.trainingTargets = [`NanoWakeWord ${n.toUpperCase()}`], Z("nww-revalidate", !0), Y.trainingStages = [], Y.training = {
		running: !0,
		exit_code: null,
		log_lines: [`Revalidating existing NanoWakeWord ${n.toUpperCase()} candidate…`]
	}, Y.activeView = "training";
	try {
		await ys("/api/revalidate_nanowakeword", {
			architecture: n,
			safe_word: t
		}), hu();
	} catch (e) {
		Y.training = {
			running: !1,
			exit_code: 1,
			log_lines: [e instanceof Error ? e.message : String(e)]
		}, $(e, "NanoWakeWord candidate revalidation could not start.");
	} finally {
		Z("nww-revalidate", !1);
	}
}
function pu(e) {
	if (X("session") || [
		"training-start",
		"boundary-start",
		"oww-retry",
		"nww-revalidate"
	].some(X)) return;
	let t = Y.training.running;
	!t && e.running && (Y.trainingStages = [], Y.trainingTargets = [], Y.trainingOverview = null, _u = -Infinity), Sl({
		...rl(),
		...e
	}), t && !e.running && (_u = -Infinity, cl?.refresh(), e.exit_code !== null && Q(e.exit_code === 0 ? "Training finished successfully." : `Training ended with exit ${e.exit_code}.`, e.exit_code === 0 ? "success" : "error"));
}
async function mu(e) {
	if (X()) return;
	let t = [];
	e.status && t.push(vs("/api/train_status").then((e) => pu(e.training || rl()))), e.panels && (t.push(bu()), t.push(wl(!1), kl(!0), Al(!0), zl(!1), Wl(!0), Gl(!0, !0)), Y.activeView === "data" && Date.now() - fl >= 3e4 && (fl = Date.now(), Xl(!0).catch(() => void 0))), await Promise.allSettled(t);
}
function hu() {
	cl?.refresh();
}
var gu = 0, _u = -Infinity, vu = !1, yu = null;
function bu() {
	if (yu) return yu;
	if (Date.now() - _u < 15e3) return Promise.resolve();
	_u = Date.now();
	let e = gu;
	return yu = (async () => {
		try {
			let t;
			try {
				t = await vs(vu ? "/static/training-overview.json" : "/api/training_overview");
			} catch (e) {
				if (vu || !/Not Found|404/i.test(String(e))) throw e;
				vu = !0, t = await vs("/static/training-overview.json");
			}
			let n = t.overview;
			if (e !== gu || !n || !Array.isArray(n.stages) || vu && (!t.generated_at || Date.now() - Number(t.generated_at) > 45e3) || n.run_id && Y.training.run_id && n.run_id !== Y.training.run_id || n.safe_word && Y.training.safe_word && n.safe_word !== Y.training.safe_word || !!n.running !== Y.training.running) return;
			Y.trainingOverview = n;
		} catch {}
	})().finally(() => {
		yu = null;
	}), yu;
}
async function xu() {
	let e = ++gu;
	Z("bootstrap", !0);
	try {
		let t = await vs("/api/session");
		if (e !== gu) return;
		Cl(t), Ol();
	} catch {}
	e === gu && (Z("bootstrap", !1), Y.training.running && (Y.activeView = "training"), Y.initialized = !0, cl?.stop(), cl = nl({
		synchronize: mu,
		training: (e) => pu(e),
		state: (e) => {
			Y.liveState = e;
		}
	}), cl.start());
}
function Su() {
	gu += 1, Z("bootstrap", !1), cl?.stop(), cl = null, _u = -Infinity;
}
function Cu(e) {
	if (!e) return "";
	let t = new Date(String(e));
	return Number.isNaN(t.getTime()) ? String(e) : t.toLocaleString();
}
function wu(e) {
	let t = Math.max(0, Number(e) || 0);
	if (t < 1024) return `${Math.round(t)} B`;
	let n = [
		"KB",
		"MB",
		"GB",
		"TB"
	], r = t / 1024, i = n[0];
	for (let e = 1; e < n.length && r >= 1024; e += 1) r /= 1024, i = n[e];
	return `${r >= 10 ? r.toFixed(1) : r.toFixed(2)} ${i}`;
}
function Tu(e) {
	if (!e) return "16 kHz · mono · 16-bit WAV";
	let t = Number(e.sample_rate || e.sample_rate_hz || 16e3), n = Number(e.channels || 1) === 1 ? "mono" : `${e.channels} channels`, r = Number(e.bits_per_sample || e.sample_width_bits || 16);
	return `${Math.round(t / 1e3)} kHz · ${n} · ${r}-bit`;
}
function Eu(e) {
	if (e.blocked_by_vad) return {
		label: "Blocked by VAD",
		tone: "warning"
	};
	let t = String(e.event_type || "").toLowerCase();
	return t.includes("close") ? {
		label: e.capture_label || "Close miss",
		tone: "warning"
	} : t.includes("false") ? {
		label: e.capture_label || "False trigger",
		tone: "error"
	} : t.includes("wake") || t.includes("detect") ? {
		label: e.capture_label || "Wake trigger",
		tone: "success"
	} : {
		label: e.capture_label || "Captured",
		tone: "neutral"
	};
}
function Du(e, t) {
	return e.audio_url || `/api/audio/${t}/${encodeURIComponent(e.saved_as)}`;
}
//#endregion
//#region src/components/AudioTrimModal.vue?vue&type=script&setup=true&lang.ts
var Ou = {
	class: "modal trim-modal",
	role: "dialog",
	"aria-modal": "true",
	"aria-label": "Trim audio"
}, ku = { class: "modal-head" }, Au = {
	key: 0,
	class: "empty-state"
}, ju = { class: "range-grid" }, Mu = ["max"], Nu = ["min", "max"], Pu = { class: "row space" }, Fu = { class: "pill" }, Iu = {
	key: 0,
	class: "pill success"
}, Lu = { class: "row modal-actions" }, Ru = ["disabled"], zu = /* @__PURE__ */ fr({
	__name: "AudioTrimModal",
	setup(e) {
		let t = /* @__PURE__ */ I(null), n = /* @__PURE__ */ I(null), r = /* @__PURE__ */ I(0), i = /* @__PURE__ */ I(0), a = /* @__PURE__ */ I(0), o = /* @__PURE__ */ I([]), s = /* @__PURE__ */ I(!1), c = /* @__PURE__ */ I(!1);
		Nn(() => Y.trimItem, async (e) => {
			if (!e) {
				n.value = null;
				return;
			}
			s.value = !0;
			try {
				let t = `/api/audio/${encodeURIComponent(Y.trimBucket)}/${encodeURIComponent(e.saved_as)}`, s = await fetch(t);
				if (!s.ok) throw Error("Audio could not be loaded.");
				let c = new (window.AudioContext || window.webkitAudioContext)();
				n.value = await c.decodeAudioData(await s.arrayBuffer()), r.value = n.value.duration, i.value = 0, a.value = r.value, await c.close();
				try {
					let t = await _s(`/api/samples/${encodeURIComponent(Y.trimBucket)}/${encodeURIComponent(e.saved_as)}/vad`, { method: "POST" });
					o.value = Array.isArray(t.segments) ? t.segments : [], o.value.length && (i.value = Math.max(0, Number(o.value[0].start || 0)), a.value = Math.min(r.value, Number(o.value[0].end || r.value)));
				} catch {
					o.value = [];
				}
				await hn(), d();
			} catch (e) {
				Q(e instanceof Error ? e.message : "Audio could not be loaded.", "error"), l();
			} finally {
				s.value = !1;
			}
		}, { immediate: !0 }), Nn([i, a], () => d());
		function l() {
			Y.trimItem = null, n.value = null, o.value = [];
		}
		function u() {
			let e = o.value[0];
			e && (i.value = Number(e.start), a.value = Number(e.end));
		}
		function d() {
			let e = t.value, s = n.value;
			if (!e || !s || !r.value) return;
			let c = e.getBoundingClientRect();
			if (!c.width || !c.height) return;
			let l = window.devicePixelRatio || 1;
			e.width = Math.round(c.width * l), e.height = Math.round(c.height * l);
			let u = e.getContext("2d");
			if (!u) return;
			u.scale(l, l);
			let d = c.width, f = c.height, p = f / 2, m = s.getChannelData(0), h = Math.max(1, Math.floor(m.length / d));
			u.clearRect(0, 0, d, f), u.strokeStyle = "rgba(222, 218, 212, .24)", u.lineWidth = 1, u.beginPath();
			for (let e = 0; e < d; e += 1) {
				let t = 1, n = -1;
				for (let r = 0; r < h; r += 1) {
					let i = m[Math.floor(e) * h + r] || 0;
					t = Math.min(t, i), n = Math.max(n, i);
				}
				u.moveTo(e, p + t * p * .84), u.lineTo(e, p + n * p * .84);
			}
			u.stroke();
			let g = i.value / r.value * d, _ = a.value / r.value * d;
			u.fillStyle = "rgba(8, 8, 9, .66)", u.fillRect(0, 0, g, f), u.fillRect(_, 0, d - _, f), u.fillStyle = "rgba(255, 145, 52, .12)", u.fillRect(g, 0, _ - g, f), u.strokeStyle = "#ff9134", u.lineWidth = 2;
			for (let e of [g, _]) u.beginPath(), u.moveTo(e, 0), u.lineTo(e, f), u.stroke();
			u.strokeStyle = "rgba(68, 225, 165, .55)";
			for (let e of o.value) {
				let t = e.start / r.value * d;
				u.beginPath(), u.moveTo(t, 0), u.lineTo(t, f), u.stroke();
			}
		}
		function f() {
			let e = n.value;
			if (!e) return;
			let t = new (window.AudioContext || window.webkitAudioContext)(), r = t.createBufferSource();
			r.buffer = e, r.connect(t.destination), r.start(0, i.value, Math.max(.01, a.value - i.value)), r.onended = () => void t.close();
		}
		async function p() {
			let e = n.value;
			if (!e) throw Error("Audio is not loaded.");
			let t = Math.floor(i.value * e.sampleRate), r = Math.min(Math.floor(a.value * e.sampleRate), e.length), o = 16e3, s;
			if (e.sampleRate === o) s = e.getChannelData(0).slice(t, r);
			else {
				let n = Math.max(1, Math.floor((r - t) * o / e.sampleRate)), c = new OfflineAudioContext(1, n, o), l = c.createBufferSource();
				l.buffer = e, l.connect(c.destination), l.start(0, i.value, a.value - i.value), s = (await c.startRendering()).getChannelData(0);
			}
			let c = /* @__PURE__ */ new ArrayBuffer(44 + s.length * 2), l = new DataView(c);
			l.setUint32(0, 1380533830, !1), l.setUint32(4, 36 + s.length * 2, !0), l.setUint32(8, 1463899717, !1), l.setUint32(12, 1718449184, !1), l.setUint32(16, 16, !0), l.setUint16(20, 1, !0), l.setUint16(22, 1, !0), l.setUint32(24, o, !0), l.setUint32(28, o * 2, !0), l.setUint16(32, 2, !0), l.setUint16(34, 16, !0), l.setUint32(36, 1684108385, !1), l.setUint32(40, s.length * 2, !0);
			for (let e = 0; e < s.length; e += 1) l.setInt16(44 + e * 2, Math.max(-32768, Math.min(32767, Math.round(s[e] * 32767))), !0);
			return new Blob([c], { type: "audio/wav" });
		}
		async function m() {
			let e = Y.trimItem;
			if (e) {
				c.value = !0;
				try {
					let t = new FormData();
					t.append("file", await p(), "trimmed.wav"), t.append("bucket", Y.trimBucket), t.append("source_file", e.saved_as), t.append("start_time", i.value.toFixed(3)), t.append("end_time", a.value.toFixed(3));
					let n = await _s("/api/samples/trim", {
						method: "POST",
						body: t
					});
					l(), await kl(!0), Q(n.message || "Trimmed sample saved.");
				} catch (e) {
					Q(e instanceof Error ? e.message : "Trim failed.", "error");
				} finally {
					c.value = !1;
				}
			}
		}
		function h() {
			Y.trimItem && d();
		}
		return window.addEventListener("resize", h), Ar(() => window.removeEventListener("resize", h)), (e, n) => (V(), aa(Jn, { to: "body" }, [L(Y).trimItem ? (V(), H("div", {
			key: 0,
			class: "modal-backdrop",
			onClick: ss(l, ["self"])
		}, [U("section", Ou, [
			U("header", ku, [U("div", null, [n[2] ||= U("span", { class: "eyebrow" }, "Audio editor", -1), U("h2", null, "Trim " + N(L(Y).trimItem.saved_as), 1)]), U("button", {
				type: "button",
				class: "button ghost",
				onClick: l
			}, "Close")]),
			n[3] ||= U("p", { class: "muted" }, "Keep the spoken wake phrase and remove excess silence or noise. VAD markers appear in green.", -1),
			s.value ? (V(), H("div", Au, "Loading waveform…")) : (V(), H(B, { key: 1 }, [
				U("canvas", {
					ref_key: "canvas",
					ref: t,
					class: "waveform"
				}, null, 512),
				U("div", ju, [U("label", null, [U("span", null, "Start · " + N(i.value.toFixed(2)) + "s", 1), R(U("input", {
					"onUpdate:modelValue": n[0] ||= (e) => i.value = e,
					type: "range",
					min: "0",
					max: Math.max(0, a.value - .01),
					step: ".01"
				}, null, 8, Mu), [[
					Qo,
					i.value,
					void 0,
					{ number: !0 }
				]])]), U("label", null, [U("span", null, "End · " + N(a.value.toFixed(2)) + "s", 1), R(U("input", {
					"onUpdate:modelValue": n[1] ||= (e) => a.value = e,
					type: "range",
					min: Math.min(r.value, i.value + .01),
					max: r.value,
					step: ".01"
				}, null, 8, Nu), [[
					Qo,
					a.value,
					void 0,
					{ number: !0 }
				]])])]),
				U("div", Pu, [U("span", Fu, "Selection " + N(Math.max(0, a.value - i.value).toFixed(2)) + "s", 1), o.value.length ? (V(), H("span", Iu, N(o.value.length) + " speech segment" + N(o.value.length === 1 ? "" : "s"), 1)) : K("", !0)]),
				U("div", Lu, [
					U("button", {
						type: "button",
						onClick: f
					}, "Play selection"),
					o.value.length ? (V(), H("button", {
						key: 0,
						type: "button",
						onClick: u
					}, "Select first VAD")) : K("", !0),
					U("button", {
						type: "button",
						class: "button primary",
						disabled: c.value,
						onClick: m
					}, N(c.value ? "Saving…" : "Save trim"), 9, Ru)
				])
			], 64))
		])])) : K("", !0)]));
	}
}), Bu = { class: "welcome-workspace" }, Vu = {
	key: 0,
	class: "welcome-intro"
}, Hu = {
	key: 1,
	class: "workspace-heading"
}, Uu = ["disabled"], Wu = {
	key: 2,
	class: "welcome-tasks"
}, Gu = { class: "welcome-task" }, Ku = ["disabled"], qu = { class: "welcome-task" }, Ju = { class: "workspace-section-title" }, Yu = { key: 0 }, Xu = {
	key: 3,
	class: "panel empty-state",
	role: "status"
}, Zu = {
	key: 4,
	class: "panel empty-state"
}, Qu = { class: "workspace-word-icon" }, $u = { class: "row" }, ed = { class: "workspace-word-actions" }, td = ["onClick"], nd = { key: 0 }, rd = {
	key: 5,
	class: "workspace-note"
}, id = /* @__PURE__ */ fr({
	__name: "TrainerWelcome",
	props: { library: { type: Boolean } },
	emits: [
		"create",
		"open",
		"browse"
	],
	setup(e) {
		let t = q(() => Y.wakeWordLibrary);
		function n(e) {
			return Y.modelHistory.find((t) => t.safe_word === e.safe_word && t.is_current)?.summary || (e.published_run_id ? void 0 : e.latest_run?.summary);
		}
		function r(e) {
			return (n(e)?.models.find((e) => e.id === "micro"))?.metrics.filter((e) => ["Recall", "False accepts"].includes(e.label)).map((e) => `${e.label} ${e.value}`).join(" · ") || "";
		}
		return (i, a) => (V(), H("div", Bu, [
			e.library ? (V(), H("header", Hu, [a[5] ||= U("div", null, [
				U("span", { class: "eyebrow" }, "Your library"),
				U("h2", null, "Wake words"),
				U("p", null, "Each phrase keeps its results, JSON links, recordings, and saved versions.")
			], -1), U("button", {
				type: "button",
				class: "primary",
				disabled: L(Y).training.running,
				onClick: a[0] ||= (e) => i.$emit("create")
			}, [W(J, { name: "plus" }), a[4] ||= G("New wake word", -1)], 8, Uu)])) : (V(), H("header", Vu, [...a[3] ||= [
				U("span", { class: "eyebrow" }, "Wake Word Trainer", -1),
				U("h2", null, "What would you like to do?", -1),
				U("p", null, "Train a new phrase, or find the right version of one you already use.", -1)
			]])),
			e.library ? K("", !0) : (V(), H("div", Wu, [U("section", Gu, [
				W(J, { name: "plus" }),
				a[7] ||= U("h3", null, "Train a new word", -1),
				a[8] ||= U("p", null, "Choose a phrase, add recordings, and create your first trained version.", -1),
				U("button", {
					type: "button",
					class: "primary",
					disabled: L(Y).training.running,
					onClick: a[1] ||= (e) => i.$emit("create")
				}, [W(J, { name: "next" }), a[6] ||= G("Create a wake word", -1)], 8, Ku)
			]), U("section", qu, [
				W(J, { name: "folder" }),
				a[10] ||= U("h3", null, "Use an existing word", -1),
				a[11] ||= U("p", null, "Review its results, choose a version, and get its bundle or ESPHome JSON.", -1),
				U("button", {
					type: "button",
					onClick: a[2] ||= (e) => i.$emit("browse")
				}, [W(J, { name: "next" }), a[9] ||= G("Browse wake words", -1)])
			])])),
			U("div", Ju, [a[12] ||= U("h3", null, "Your wake words", -1), L(Y).libraryLoaded ? (V(), H("small", Yu, N(t.value.length) + " saved " + N(t.value.length === 1 ? "word" : "words"), 1)) : K("", !0)]),
			L(Y).libraryLoaded ? t.value.length ? K("", !0) : (V(), H("div", Zu, "Your first wake word will appear here with its recordings, models, and training history.")) : (V(), H("div", Xu, "Loading saved wake words…")),
			(V(!0), H(B, null, z(t.value, (e) => (V(), H("article", {
				key: e.safe_word,
				class: "workspace-word-row"
			}, [
				U("div", Qu, [W(J, { name: e.has_published_bundle ? "wave" : "file" }, null, 8, ["name"])]),
				U("div", null, [U("div", $u, [U("h3", null, N(e.phrase), 1), U("span", { class: M(["pill", n(e)?.tone || ""]) }, N(n(e)?.overall || (e.has_published_bundle ? "Published · results unavailable" : "Draft")), 3)]), U("p", null, [G(N(e.run_count) + " saved " + N(e.run_count === 1 ? "run" : "runs") + " · " + N(e.personal_count || 0) + " recordings", 1), e.dataset_size_bytes == null ? K("", !0) : (V(), H(B, { key: 0 }, [G(" · " + N(L(wu)(e.dataset_size_bytes)) + " retained", 1)], 64))])]),
				U("div", ed, [U("button", {
					type: "button",
					onClick: (t) => i.$emit("open", e)
				}, [W(J, { name: "external" }), a[13] ||= G("Open word", -1)], 8, td), r(e) ? (V(), H("small", nd, "MicroWakeWord · " + N(r(e)), 1)) : K("", !0)])
			]))), 128)),
			L(Y).training.running ? (V(), H("p", rd, "A training run is in progress. You can open words and use their existing JSON links.")) : K("", !0)
		]));
	}
}), ad = { class: "workspace-heading word-heading" }, od = { key: 0 }, sd = ["disabled"], cd = {
	class: "panel word-live-bundle",
	"aria-labelledby": "word-live-title"
}, ld = { class: "row space" }, ud = { class: "word-live-intro" }, dd = { class: "word-live-icon" }, fd = { class: "row" }, pd = {
	key: 0,
	class: "pill success",
	"aria-live": "polite"
}, md = { key: 0 }, hd = { key: 1 }, gd = {
	key: 0,
	class: "row"
}, _d = {
	key: 0,
	class: "word-json"
}, vd = ["href", "aria-label"], yd = {
	key: 0,
	class: "version-toolbar"
}, bd = { class: "row" }, xd = {
	key: 0,
	class: "row"
}, Sd = {
	key: 0,
	value: ""
}, Cd = ["value"], wd = { key: 1 }, Td = {
	class: "row word-version-meta",
	"aria-live": "polite"
}, Ed = { key: 1 }, Dd = ["disabled"], Od = [
	"id",
	"aria-selected",
	"tabindex",
	"onClick",
	"onKeydown"
], kd = {
	key: 0,
	class: "nav-count"
}, Ad = ["aria-labelledby"], jd = { class: "word-results-heading" }, Md = { key: 0 }, Nd = { key: 1 }, Pd = { class: "word-results-grid" }, Fd = {
	class: "panel word-results-card",
	"aria-labelledby": "word-models-title"
}, Id = { key: 0 }, Ld = {
	key: 0,
	class: "pill success"
}, Rd = {
	key: 1,
	class: "pill warning"
}, zd = { key: 0 }, Bd = {
	key: 1,
	class: "word-json"
}, Vd = {
	key: 0,
	class: "result-metrics"
}, Hd = {
	class: "panel word-results-card",
	"aria-labelledby": "word-verifier-title"
}, Ud = { class: "row space" }, Wd = { key: 0 }, Gd = {
	key: 1,
	class: "word-verifier-metrics"
}, Kd = { class: "word-json" }, qd = {
	key: 0,
	class: "result-metrics"
}, Jd = { key: 1 }, Yd = { key: 0 }, Xd = { key: 1 }, Zd = {
	key: 0,
	class: "row"
}, Qd = ["onClick"], $d = ["href", "aria-label"], ef = { class: "workspace-advanced" }, tf = { class: "stack" }, nf = ["href"], rf = {
	key: 0,
	class: "workspace-note"
}, af = {
	key: 1,
	class: "workspace-note"
}, of = { class: "panel" }, sf = { class: "workspace-section-title" }, cf = { class: "pill" }, lf = {
	key: 0,
	class: "empty-state"
}, uf = {
	key: 0,
	class: "pill success"
}, df = {
	key: 1,
	class: "pill"
}, ff = { key: 0 }, pf = { class: "row" }, mf = ["aria-label", "onClick"], hf = ["disabled", "onClick"], gf = [
	"aria-label",
	"disabled",
	"onClick"
], _f = {
	key: 0,
	class: "panel"
}, vf = { class: "workspace-section-title" }, yf = { class: "comparison-grid" }, bf = { class: "row" }, xf = { class: "pill" }, Sf = ["onClick"], Cf = {
	key: 2,
	class: "panel"
}, wf = { class: "workspace-section-title" }, Tf = ["disabled"], Ef = {
	key: 3,
	class: "panel"
}, Df = { class: "workspace-section-title" }, Of = ["disabled"], kf = { id: "word-publish-title" }, Af = { id: "word-publish-copy" }, jf = { class: "row" }, Mf = ["disabled"], Nf = /* @__PURE__ */ fr({
	__name: "WordWorkspace",
	props: { word: {} },
	emits: ["retrain", "recordings"],
	setup(e) {
		let t = e, n = [
			{
				id: "results",
				label: "Results & JSON"
			},
			{
				id: "versions",
				label: "Versions"
			},
			{
				id: "recordings",
				label: "Recordings"
			},
			{
				id: "manage",
				label: "Manage"
			}
		], r = /* @__PURE__ */ I("results"), i = /* @__PURE__ */ I(), a = /* @__PURE__ */ I(null), o = /* @__PURE__ */ I(""), s = /* @__PURE__ */ I(), c = /* @__PURE__ */ I(), l = /* @__PURE__ */ I(), u = q(() => Y.modelHistory.filter((e) => e.safe_word === t.word.safe_word)), d = q(() => u.value.find((e) => t.word.published_run_id ? e.run_id === t.word.published_run_id : e.is_current)), f = q(() => Y.wakeWords.find((e) => e.key === t.word.safe_word)), p = q(() => t.word.has_published_bundle || !!d.value || !!f.value), m = q(() => u.value.find((e) => e.run_id === a.value) ?? d.value ?? (p.value ? void 0 : u.value[0])), h = q({
			get: () => m.value?.run_id ?? "",
			set: (e) => {
				a.value = e === d.value?.run_id ? null : e, r.value = "results", o.value = "";
			}
		}), g = q(() => Y.languages.find((e) => e.code === t.word.language)?.label || t.word.language), _ = q(() => m.value?.summary), v = q(() => (_.value?.models || []).filter((e) => e.id !== "wake_verifier")), y = q(() => {
			let e = f.value;
			if (m.value || !e) return [];
			let t = [], n = e.available_engines || [];
			if (n.includes("micro_wake_word") || e.model_url) {
				let { calibration_recall: n, calibration_false_accepts_per_hour: r } = e, i = [typeof n == "number" ? `${(n * 100).toFixed(1)}% recall` : "", typeof r == "number" ? `${r.toFixed(2)} false accepts/hr` : ""];
				t.push({
					label: "MicroWakeWord",
					detail: i.filter(Boolean).join(" · ")
				});
			}
			(n.includes("open_wake_word") || e.openwakeword_model_url) && t.push({
				label: "openWakeWord",
				quality: e.openwakeword_quality_status
			});
			for (let n of e.nanowakeword_architectures || Object.keys(e.nanowakeword_models || {})) t.push({
				label: `NanoWakeWord ${n.toUpperCase()}`,
				quality: e.nanowakeword_quality_status?.[n]
			});
			if (e.wake_boundary_available) {
				let n = e.wake_boundary_threshold;
				t.push({
					label: "Wake boundary",
					detail: typeof n == "number" ? `Threshold ${n.toFixed(2)}` : ""
				});
			}
			return t;
		}), b = q(() => m.value ? te(m.value) : f.value?.wake_verifier), x = q(() => (b.value?.metrics || []).filter((e) => e.label === "Genuine wakes kept in room mixes" || e.label === "False wakes blocked in room mixes")), S = q(() => (x.value.length ? x.value : b.value?.metrics.slice(0, 2)) || []), C = q(() => (b.value?.metrics || []).filter((e) => !S.value.includes(e))), w = q(() => ({
			bundle: String(f.value?.json_url || f.value?.url || f.value?.jsonUrl || ""),
			esphome: String(f.value?.esphome_json_url || f.value?.esphomeJsonUrl || "")
		})), ee = q(() => [{
			label: "Tater bundle JSON",
			url: w.value.bundle
		}, {
			label: "ESPHome JSON",
			url: w.value.esphome
		}].filter((e) => e.url)), T = q(() => !Y.training.running && !X("version-publish") && !X("version-delete")), E = q(() => u.value.find((e) => e.run_id === o.value)), D = q(() => new Map([...O(d.value), ...O(E.value)].map((e) => [e.id, e.label])));
		function te(e) {
			return e?.wake_verifier ?? e?.summary?.wake_verifier ?? e?.summary?.models?.find((e) => e.id === "wake_verifier");
		}
		function O(e) {
			let t = (e?.summary?.models || []).filter((e) => e.id !== "wake_verifier"), n = te(e);
			return n ? [...t, n] : t;
		}
		function ne(e, t) {
			return O(e).find((e) => e.id === t);
		}
		Nn(() => t.word.safe_word, () => {
			a.value = null, r.value = "results", o.value = "", s.value?.close(), c.value = void 0;
		});
		function k(e) {
			return e ? `v${e.version || u.value.length - u.value.indexOf(e)}` : "Live bundle";
		}
		function A(e) {
			return e.run_id === d.value?.run_id;
		}
		function re(e) {
			h.value = e.run_id;
		}
		function j(e, t) {
			let a = {
				ArrowLeft: (t + n.length - 1) % n.length,
				ArrowRight: (t + 1) % n.length,
				Home: 0,
				End: n.length - 1
			}, o = n[a[e.key]];
			o && (e.preventDefault(), r.value = o.id, i.value?.querySelector(`#word-tab-${o.id}`)?.focus());
		}
		let ie = {
			micro: ["Recall", "False accepts"],
			open: ["Recall", "Generated stress triggers"],
			nano_cnn: ["Recall", "False-trigger test"],
			nano_gru: ["Recall", "False-trigger test"],
			boundary: ["Endpoint recall", "False endpoints"]
		};
		function ae(e) {
			let t = ie[e.id];
			return (t ? e.metrics.filter((e) => t.includes(e.label)) : e.metrics.slice(0, 2)).map((e) => `${e.value} ${e.label.toLowerCase()}`).join(" · ");
		}
		async function oe(e) {
			!e.restorable || A(e) || !T.value || (c.value = e, await hn(), s.value?.showModal());
		}
		async function se() {
			let e = t.word, n = c.value;
			!n?.restorable || n.safe_word !== e.safe_word || A(n) || !T.value || (s.value?.close(), await ql(e, n), t.word.safe_word === e.safe_word && A(n) && (re(n), await hn(), l.value?.focus()));
		}
		function ce() {
			if (m.value) return m.value.artifact_urls || {};
			let e = f.value;
			if (!e) return {};
			let t = [
				["MicroWakeWord", String(e.model_url || "")],
				["openWakeWord", String(e.openwakeword_model_url || "")],
				["Wake boundary", String(e.wake_boundary_model_url || "")]
			];
			for (let [n, r] of Object.entries(e.nanowakeword_models || {})) t.push([`NanoWakeWord ${n.toUpperCase()}`, r]);
			return Object.fromEntries(t.filter(([, e]) => e));
		}
		return (t, a) => (V(), H(B, null, [
			U("button", {
				type: "button",
				class: "workspace-back",
				onClick: a[0] ||= (e) => L(Y).activeView = "home"
			}, [W(J, { name: "back" }), a[10] ||= G("Back to start", -1)]),
			U("header", ad, [U("div", null, [U("h2", null, N(e.word.phrase), 1), g.value ? (V(), H("p", od, N(g.value), 1)) : K("", !0)]), U("button", {
				type: "button",
				class: "primary",
				disabled: L(Y).training.running || L(X)("session"),
				onClick: a[1] ||= (n) => t.$emit("retrain", e.word)
			}, [W(J, { name: "plus" }), a[11] ||= G("Train a new version", -1)], 8, sd)]),
			U("section", cd, [U("div", ld, [U("div", ud, [U("span", dd, [W(J, { name: "link" })]), U("div", null, [U("div", fd, [a[12] ||= U("h3", { id: "word-live-title" }, "Live bundle", -1), p.value ? (V(), H("span", pd, N(d.value ? `${k(d.value)} · Live` : "Live"), 1)) : K("", !0)]), p.value ? (V(), H("p", md, "Stable links for Tater, the Home Assistant bridge, and ESPHome")) : (V(), H("p", hd, "Train a version to publish JSON links for this wake word."))])]), ee.value.length ? (V(), H("div", gd, [w.value.bundle ? (V(), H("button", {
				key: 0,
				type: "button",
				class: "primary",
				onClick: a[2] ||= (e) => L(Ql)(w.value.bundle)
			}, [W(J, { name: "copy" }), a[13] ||= G("Copy Tater link", -1)])) : K("", !0), w.value.esphome ? (V(), H("button", {
				key: 1,
				type: "button",
				onClick: a[3] ||= (e) => L(Ql)(w.value.esphome)
			}, [W(J, { name: "copy" }), a[14] ||= G("Copy ESPHome link", -1)])) : K("", !0)])) : K("", !0)]), ee.value.length ? (V(), H("details", _d, [a[16] ||= U("summary", null, "Show live URLs", -1), (V(!0), H(B, null, z(ee.value, (e) => (V(), H("div", {
				key: e.label,
				class: "word-json-row"
			}, [U("div", null, [U("strong", null, N(e.label), 1), U("code", null, N(e.url), 1)]), U("a", {
				class: "button",
				href: e.url,
				target: "_blank",
				rel: "noreferrer",
				"aria-label": `View live ${e.label}`
			}, [W(J, { name: "external" }), a[15] ||= G("View JSON", -1)], 8, vd)]))), 128))])) : K("", !0)]),
			u.value.length ? (V(), H("div", yd, [U("div", bd, [u.value.length > 1 || u.value.length && p.value && !d.value ? (V(), H("label", xd, [a[17] ||= G(" Viewing version ", -1), R(U("select", {
				ref_key: "versionPicker",
				ref: l,
				"onUpdate:modelValue": a[4] ||= (e) => h.value = e
			}, [p.value && !d.value ? (V(), H("option", Sd, "Live bundle")) : K("", !0), (V(!0), H(B, null, z(u.value, (e) => (V(), H("option", {
				key: e.run_id,
				value: e.run_id
			}, N(k(e)) + N(A(e) ? " · Live" : "") + N(e === u.value[0] ? " · Latest run" : ""), 9, Cd))), 128))], 512), [[ts, h.value]])])) : (V(), H("strong", wd, N(k(m.value)), 1)), U("div", Td, [_.value ? (V(), H("span", {
				key: 0,
				class: M(["pill", _.value.tone])
			}, N(_.value.overall), 3)) : K("", !0), m.value ? (V(), H("small", Ed, "Trained " + N(L(Cu)(m.value.completed_at)) + " · " + N(m.value.run_kind === "boundary" ? "Boundary only" : "Model training"), 1)) : K("", !0)])]), m.value?.restorable && !A(m.value) ? (V(), H("button", {
				key: 0,
				type: "button",
				disabled: !T.value,
				onClick: a[5] ||= (e) => oe(m.value)
			}, N(L(X)("version-publish") ? "Publishing…" : `Make ${k(m.value)} live`), 9, Dd)) : K("", !0)])) : K("", !0),
			U("div", {
				ref_key: "tabList",
				ref: i,
				class: "workspace-subnav",
				role: "tablist",
				"aria-label": "Wake word workspace"
			}, [(V(), H(B, null, z(n, (e, t) => U("button", {
				id: `word-tab-${e.id}`,
				key: e.id,
				type: "button",
				role: "tab",
				"aria-controls": "word-panel",
				"aria-selected": r.value === e.id,
				tabindex: r.value === e.id ? 0 : -1,
				onClick: (t) => r.value = e.id,
				onKeydown: (e) => j(e, t)
			}, [G(N(e.label), 1), e.id === "versions" ? (V(), H("span", kd, N(u.value.length), 1)) : K("", !0)], 40, Od)), 64))], 512),
			U("section", {
				id: "word-panel",
				role: "tabpanel",
				"aria-labelledby": `word-tab-${r.value}`,
				class: "stack"
			}, [r.value === "results" ? (V(), H(B, { key: 0 }, [
				U("header", jd, [U("h3", null, N(m.value ? `${k(m.value)} training results` : p.value ? "Live model results" : "Training results"), 1), _.value?.message ? (V(), H("p", Md, N(_.value.message), 1)) : !m.value && p.value ? (V(), H("p", Nd, "The live bundle has no linked training report. Select a saved version to view its full results.")) : K("", !0)]),
				U("div", Pd, [U("section", Fd, [
					a[19] ||= U("h3", { id: "word-models-title" }, "Wake models", -1),
					(V(!0), H(B, null, z(v.value, (e) => (V(), H("div", {
						key: e.id,
						class: "word-model-row"
					}, [U("div", null, [U("strong", null, N(e.label), 1), U("p", null, N(ae(e) || e.message), 1)]), U("span", { class: M(["pill", e.tone]) }, N(e.rating), 3)]))), 128)),
					(V(!0), H(B, null, z(y.value, (e) => (V(), H("div", {
						key: e.label,
						class: "word-model-row"
					}, [U("div", null, [U("strong", null, N(e.label), 1), e.detail ? (V(), H("p", Id, N(e.detail), 1)) : K("", !0)]), e.quality === "passed" ? (V(), H("span", Ld, "Passed validation")) : e.quality === "low_quality" ? (V(), H("span", Rd, "Needs attention")) : K("", !0)]))), 128)),
					!v.value.length && !y.value.length ? (V(), H("p", zd, "No wake model results are available.")) : K("", !0),
					v.value.length ? (V(), H("details", Bd, [a[18] ||= U("summary", null, "More model details", -1), (V(!0), H(B, null, z(v.value, (e) => (V(), H("article", {
						key: e.id,
						class: "result-model"
					}, [
						U("h3", null, N(e.label), 1),
						U("p", null, N(e.message), 1),
						e.metrics.length ? (V(), H("dl", Vd, [(V(!0), H(B, null, z(e.metrics, (e) => (V(), H("div", { key: e.label }, [U("dt", null, N(e.label), 1), U("dd", null, N(e.value), 1)]))), 128))])) : K("", !0)
					]))), 128))])) : K("", !0)
				]), U("section", Hd, [U("div", Ud, [a[20] ||= U("h3", { id: "word-verifier-title" }, "On-device wake verifier", -1), b.value ? (V(), H("span", {
					key: 0,
					class: M(["pill", b.value.tone])
				}, N(b.value.rating), 3)) : K("", !0)]), b.value ? (V(), H(B, { key: 0 }, [
					S.value.length ? (V(), H("p", Wd, N(x.value.length ? "Noisy room test" : "Held-out audio test"), 1)) : K("", !0),
					S.value.length ? (V(), H("dl", Gd, [(V(!0), H(B, null, z(S.value, (e) => (V(), H("div", { key: e.label }, [U("dt", null, N(e.label.replace(/ in room mixes$/, "")), 1), U("dd", null, N(e.value), 1)]))), 128))])) : K("", !0),
					U("details", Kd, [
						a[21] ||= U("summary", null, "More verifier details", -1),
						U("p", null, N(b.value.message), 1),
						C.value.length ? (V(), H("dl", qd, [(V(!0), H(B, null, z(C.value, (e) => (V(), H("div", { key: e.label }, [U("dt", null, N(e.label), 1), U("dd", null, N(e.value), 1)]))), 128))])) : K("", !0)
					])
				], 64)) : (V(), H("p", Jd, "No verifier results for this version."))])]),
				m.value ? (V(), H("details", {
					key: m.value.run_id,
					class: "panel word-json word-version-json"
				}, [U("summary", null, N(k(m.value)) + " JSON links", 1), (V(!0), H(B, null, z([{
					label: "Tater bundle JSON",
					copy: "Copy bundle URL",
					url: m.value.json_url,
					empty: "No bundle was published in this run."
				}, {
					label: "ESPHome JSON",
					copy: "Copy ESPHome URL",
					url: m.value.esphome_json_url,
					empty: "No MicroWakeWord model was published in this run."
				}], (e) => (V(), H("div", {
					key: e.label,
					class: "word-json-row"
				}, [U("div", null, [U("strong", null, N(e.label), 1), e.url ? (V(), H("code", Yd, N(e.url), 1)) : (V(), H("p", Xd, N(e.empty), 1))]), e.url ? (V(), H("div", Zd, [U("button", {
					type: "button",
					onClick: (t) => L(Ql)(e.url)
				}, [W(J, { name: "copy" }), G(N(e.copy), 1)], 8, Qd), U("a", {
					class: "button",
					href: e.url,
					target: "_blank",
					rel: "noreferrer",
					"aria-label": `View ${k(m.value)} ${e.label}`
				}, [W(J, { name: "external" }), a[22] ||= G("View JSON", -1)], 8, $d)])) : K("", !0)]))), 128))])) : K("", !0),
				U("details", ef, [a[23] ||= U("summary", null, "Raw model files & technical details", -1), U("div", tf, [
					(V(!0), H(B, null, z(ce(), (e, t) => (V(), H("div", {
						key: t,
						class: "row space"
					}, [U("span", null, N(t), 1), U("a", {
						href: e,
						target: "_blank",
						rel: "noreferrer"
					}, N(String(t).endsWith(".json") ? "View artifact" : "Download model"), 9, nf)]))), 128)),
					!m.value && f.value?.wake_boundary_available ? (V(), H("p", rf, "Wake boundary model · wake boundary · threshold " + N(f.value.wake_boundary_threshold), 1)) : K("", !0),
					m.value && !m.value.restorable ? (V(), H("p", af, "This run did not publish a usable model. Its recorded results remain in history.")) : K("", !0)
				])])
			], 64)) : r.value === "versions" ? (V(), H(B, { key: 1 }, [U("section", of, [
				U("header", sf, [a[24] ||= U("div", null, [U("h3", null, "Saved versions"), U("p", null, "Open a version to see its results and JSON links.")], -1), U("span", cf, N(u.value.length) + " retained", 1)]),
				u.value.length ? K("", !0) : (V(), H("div", lf, "No saved versions yet.")),
				(V(!0), H(B, null, z(u.value, (t) => (V(), H("article", {
					key: t.run_id,
					class: "workspace-version-row"
				}, [
					U("div", null, [U("strong", null, N(k(t)), 1), A(t) ? (V(), H("span", uf, "Live")) : t === u.value[0] ? (V(), H("span", df, "Latest run")) : K("", !0)]),
					U("div", null, [U("strong", null, N(L(Cu)(t.completed_at)), 1), U("small", null, N(t.run_kind === "boundary" ? "Boundary only" : t.selected_models?.join(" + ")), 1)]),
					U("div", null, [U("span", { class: M(["pill", t.summary?.tone || ""]) }, N(t.summary?.overall || "Results unavailable"), 3), t.restorable ? K("", !0) : (V(), H("small", ff, "No usable published model"))]),
					U("div", pf, [
						U("button", {
							type: "button",
							"aria-label": `View ${k(t)} results`,
							onClick: (e) => re(t)
						}, "View results", 8, mf),
						U("button", {
							type: "button",
							disabled: !d.value || d.value.run_id === t.run_id,
							onClick: (e) => o.value = t.run_id
						}, "Compare", 8, hf),
						A(t) ? K("", !0) : (V(), H("button", {
							key: 0,
							type: "button",
							class: "danger",
							"aria-label": `Delete ${k(t)}`,
							disabled: !T.value,
							onClick: (n) => L(Jl)(e.word, t)
						}, "Delete", 8, gf))
					])
				]))), 128))
			]), E.value ? (V(), H("section", _f, [U("header", vf, [a[25] ||= U("div", null, [U("h3", null, "Compare with live version"), U("p", null, "Training datasets can change between runs. Compare matching metrics with that context.")], -1), U("button", {
				type: "button",
				onClick: a[6] ||= (e) => o.value = ""
			}, "Close comparison")]), U("div", yf, [(V(!0), H(B, null, z([d.value, E.value].filter(Boolean), (e) => (V(), H("article", { key: e.run_id }, [
				U("header", bf, [U("h3", null, N(k(e)), 1), U("span", xf, N(e?.is_current ? "Live" : "Comparing"), 1)]),
				(V(!0), H(B, null, z(D.value, ([t, n]) => (V(), H("div", {
					key: t,
					class: "comparison-model"
				}, [
					U("h3", null, N(n), 1),
					U("p", null, N(ne(e, t)?.rating || "Results unavailable"), 1),
					U("dl", null, [(V(!0), H(B, null, z(ne(e, t)?.metrics || [], (e) => (V(), H("div", { key: e.label }, [U("dt", null, N(e.label), 1), U("dd", null, N(e.value), 1)]))), 128))])
				]))), 128)),
				e && !e.is_current ? (V(), H("button", {
					key: 0,
					type: "button",
					onClick: (t) => re(e)
				}, "View " + N(k(e)), 9, Sf)) : K("", !0)
			]))), 128))])])) : K("", !0)], 64)) : r.value === "recordings" ? (V(), H("section", Cf, [U("header", wf, [U("div", null, [U("h3", null, "Recordings for “" + N(e.word.phrase) + "”", 1), U("p", null, N(e.word.personal_count || 0) + " personal recordings · " + N(e.word.negative_count || 0) + " reviewed negatives", 1)]), U("button", {
				type: "button",
				disabled: L(Y).training.running && L(Y).session.safe_word !== e.word.safe_word,
				onClick: a[7] ||= (n) => t.$emit("recordings", e.word)
			}, [W(J, { name: "plus" }), a[26] ||= G("Manage recordings", -1)], 8, Tf)]), a[27] ||= U("p", { class: "workspace-note" }, "Review, upload, trim, or restore recordings in the sample manager. Existing versions keep their original models and results.", -1)])) : r.value === "manage" ? (V(), H("section", Ef, [U("header", Df, [a[28] ||= U("div", null, [U("h3", null, "Permanent deletion"), U("p", null, "Remove this word, its recordings, and all saved versions from the Trainer.")], -1), U("button", {
				type: "button",
				class: "danger",
				disabled: L(Y).training.running || L(X)("word-delete") || L(X)("version-delete") || L(X)("version-publish"),
				onClick: a[8] ||= (t) => L(Yl)(e.word)
			}, N(L(X)("word-delete") ? "Deleting…" : "Delete wake word"), 9, Of)])])) : K("", !0)], 8, Ad),
			U("dialog", {
				ref_key: "publishDialog",
				ref: s,
				class: "modal word-publish-dialog",
				"aria-labelledby": "word-publish-title",
				"aria-describedby": "word-publish-copy"
			}, [c.value ? (V(), H(B, { key: 0 }, [
				U("h3", kf, "Make " + N(k(c.value)) + " live?", 1),
				U("p", Af, "The existing live JSON links for “" + N(e.word.phrase) + "” will serve " + N(k(c.value)) + ".", 1),
				U("div", jf, [U("button", {
					type: "button",
					autofocus: "",
					onClick: a[9] ||= (e) => s.value?.close()
				}, "Cancel"), U("button", {
					type: "button",
					class: "primary",
					disabled: !T.value,
					onClick: se
				}, "Make " + N(k(c.value)) + " live", 9, Mf)])
			], 64)) : K("", !0)], 512)
		], 64));
	}
}), Pf = { class: "app-shell trainer-shell" }, Ff = { class: "workspace-topbar" }, If = { class: "workspace-brand" }, Lf = { class: "local-trainer-status" }, Rf = ["title"], zf = {
	class: "workspace-nav",
	"aria-label": "Trainer areas"
}, Bf = ["aria-current", "onClick"], Vf = {
	key: 0,
	class: "nav-count"
}, Hf = ["aria-current"], Uf = { class: "workspace-more" }, Wf = {
	key: 0,
	class: "training-status-strip"
}, Gf = { class: "row" }, Kf = { class: "main-content workspace-main" }, qf = {
	key: 0,
	class: "loading-panel",
	role: "status"
}, Jf = { class: "workspace-heading" }, Yf = { class: "eyebrow" }, Xf = {
	key: 0,
	class: "pill"
}, Zf = {
	class: "wizard-steps",
	"aria-label": "Setup progress"
}, Qf = [
	"aria-current",
	"disabled",
	"onClick"
], $f = { class: "workspace-heading" }, ep = { class: "training-workspace-grid" }, tp = { class: "panel training-stages-panel" }, np = { class: "workspace-section-title" }, rp = { key: 0 }, ip = { key: 1 }, ap = {
	key: 0,
	class: "accepted-speech-progress"
}, op = { class: "accepted-speech-heading" }, sp = ["aria-valuenow", "aria-valuemax"], cp = { class: "console-progress-head" }, lp = ["aria-valuenow"], up = {
	key: 0,
	class: "console-progress-facts"
}, dp = {
	key: 2,
	class: "training-stage-list",
	"aria-label": "Overall training stages"
}, fp = ["aria-current"], pp = { key: 0 }, mp = { key: 1 }, hp = { class: "stack" }, gp = { class: "panel" }, _p = { class: "training-run-summary" }, vp = { key: 0 }, yp = {
	key: 0,
	class: "training-summary-card"
}, bp = { class: "training-summary-grid" }, xp = {
	key: 0,
	class: "summary-metrics"
}, Sp = { class: "wizard-actions" }, Cp = ["disabled"], wp = ["disabled"], Tp = {
	key: 2,
	class: "workspace-note"
}, Ep = {
	key: 0,
	class: "panel"
}, Dp = { class: "panel-head" }, Op = { class: "form-grid phrase-form" }, kp = { class: "field wide" }, Ap = ["disabled"], jp = { class: "field" }, Mp = ["disabled"], Np = ["value"], Pp = {
	key: 0,
	class: "field"
}, Fp = ["disabled"], Ip = ["value"], Lp = { class: "field" }, Rp = ["disabled"], zp = ["disabled"], Bp = ["disabled"], Vp = ["disabled"], Hp = {
	key: 0,
	class: "workspace-note"
}, Up = { class: "row form-actions" }, Wp = ["disabled"], Gp = ["disabled"], Kp = ["disabled"], qp = {
	key: 1,
	class: "panel"
}, Jp = { class: "panel-head" }, Yp = { class: "stats" }, Xp = { class: "model-picker" }, Zp = {
	class: "model-choice-grid",
	role: "group",
	"aria-label": "Wake-word models to train"
}, Qp = ["aria-pressed"], $p = ["aria-pressed"], em = ["aria-pressed"], tm = {
	key: 0,
	class: "nano-architecture-panel"
}, nm = { class: "nano-architecture-heading" }, rm = {
	class: "nano-architecture-grid",
	role: "group",
	"aria-label": "NanoWakeWord architectures"
}, im = ["aria-pressed"], am = ["aria-pressed"], om = {
	key: 1,
	class: "hard-negative-card"
}, sm = { class: "hard-negative-head" }, cm = { class: "hard-negative-engines" }, lm = { class: "field" }, um = ["aria-invalid"], dm = {
	key: 0,
	role: "alert"
}, fm = { key: 1 }, pm = {
	key: 0,
	class: "row"
}, mm = ["disabled"], hm = { class: "wizard-actions" }, gm = ["disabled"], _m = { class: "workspace-advanced" }, vm = { class: "row" }, ym = ["disabled"], bm = ["disabled"], xm = {
	key: 2,
	class: "panel"
}, Sm = { class: "workspace-summary" }, Cm = { class: "wizard-actions" }, wm = ["disabled"], Tm = { class: "hero auto-hero" }, Em = { class: "panel" }, Dm = { class: "toggle-list" }, Om = { class: "form-grid" }, km = { class: "field" }, Am = { class: "field" }, jm = {
	key: 0,
	class: "field"
}, Mm = ["value"], Nm = { class: "field wide" }, Pm = ["value"], Fm = { class: "field" }, Im = { class: "panel" }, Lm = { class: "form-grid" }, Rm = { class: "field" }, zm = { class: "field" }, Bm = { class: "model-picker" }, Vm = {
	class: "model-choice-grid",
	role: "group",
	"aria-label": "Auto Training wake-word models"
}, Hm = ["aria-pressed"], Um = ["aria-pressed"], Wm = ["aria-pressed"], Gm = {
	key: 0,
	class: "nano-architecture-panel"
}, Km = { class: "nano-architecture-heading" }, qm = {
	class: "nano-architecture-grid",
	role: "group",
	"aria-label": "Auto Training NanoWakeWord architectures"
}, Jm = ["aria-pressed"], Ym = ["aria-pressed"], Xm = {
	key: 1,
	class: "hard-negative-card"
}, Zm = { class: "hard-negative-head" }, Qm = { class: "hard-negative-engines" }, $m = { class: "field" }, eh = ["aria-invalid"], th = {
	key: 0,
	role: "alert"
}, nh = { key: 1 }, rh = {
	key: 0,
	class: "row"
}, ih = ["disabled"], ah = {
	key: 0,
	class: "training-summary-card"
}, oh = { class: "training-summary-grid" }, sh = {
	key: 0,
	class: "summary-metrics"
}, ch = { class: "stats" }, lh = { class: "format-value" }, uh = { class: "format-value" }, dh = { class: "panel" }, fh = { class: "form-grid" }, ph = { class: "field wide" }, mh = { class: "field wide" }, hh = { class: "link-row" }, gh = ["disabled"], _h = ["disabled"], vh = { class: "toggle-list compact" }, yh = { class: "panel action-panel" }, bh = { class: "action-grid" }, xh = ["disabled"], Sh = ["disabled"], Ch = ["disabled"], wh = ["disabled"], Th = { class: "audit" }, Eh = { class: "hero capture-hero" }, Dh = { class: "panel" }, Oh = { class: "panel-head" }, kh = ["disabled"], Ah = { class: "stats" }, jh = { class: "panel" }, Mh = {
	key: 0,
	class: "empty-state"
}, Nh = {
	key: 1,
	class: "audio-list"
}, Ph = {
	key: 0,
	class: "meta-row"
}, Fh = ["onUpdate:modelValue"], Ih = ["value"], Lh = {
	key: 1,
	class: "transcript"
}, Rh = {
	key: 2,
	class: "transcript"
}, zh = ["src"], Bh = ["disabled", "onClick"], Vh = ["disabled", "onClick"], Hh = ["disabled", "onClick"], Uh = {
	key: 0,
	class: "hero samples-hero"
}, Wh = { class: "pill hero-pill" }, Gh = { class: "panel" }, Kh = { class: "panel-head sample-head" }, qh = { class: "segment-control" }, Jh = { class: "row toolbar" }, Yh = ["disabled"], Xh = ["disabled"], Zh = ["disabled"], Qh = {
	key: 0,
	class: "empty-state"
}, $h = {
	key: 1,
	class: "audio-list compact-list"
}, eg = { class: "row" }, tg = {
	key: 0,
	class: "pill warning"
}, ng = {
	key: 0,
	class: "transcript"
}, rg = {
	key: 1,
	class: "transcript"
}, ig = ["src"], ag = ["onClick"], og = ["onClick"], sg = ["disabled", "onClick"], cg = {
	key: 2,
	class: "pagination"
}, lg = ["disabled"], ug = ["disabled"], dg = { class: "panel" }, fg = { class: "dropzone" }, pg = ["disabled"], mg = { class: "progress-card" }, hg = { class: "progress-track" }, gg = {
	key: 1,
	class: "wizard-actions"
}, _g = { class: "hero data-hero" }, vg = { class: "pill hero-pill" }, yg = { class: "panel" }, bg = { class: "panel-head" }, xg = ["disabled"], Sg = { class: "stats" }, Cg = { class: "format-value" }, wg = {
	key: 0,
	class: "data-warning"
}, Tg = { class: "panel-head" }, Eg = { class: "number" }, Dg = { class: "data-list" }, Og = { class: "data-copy" }, kg = { class: "data-title" }, Ag = {
	key: 0,
	class: "data-note"
}, jg = { class: "data-usage" }, Mg = ["disabled", "onClick"], Ng = {
	key: 1,
	class: "panel empty-state"
}, Pg = {
	key: 1,
	class: "workspace-footer"
}, Fg = { class: "row" }, Ig = { class: "modal-head" }, Lg = { class: "row" }, Rg = {
	class: "modal link-modal",
	role: "dialog",
	"aria-modal": "true",
	"aria-label": "Link Tater"
}, zg = { class: "modal-head" }, Bg = {
	key: 0,
	class: "link-success"
}, Vg = {
	key: 1,
	class: "stack"
}, Hg = { class: "field" }, Ug = { class: "field" }, Wg = ["disabled"], Gg = "/static/images/tater-logo-primary.png", Kg = "/static/images/tater-logo-light.png", qg = 50, Jg = /* @__PURE__ */ fr({
	__name: "TrainerApp",
	setup(e) {
		let t = /* @__PURE__ */ I(null), n = /* @__PURE__ */ I(null), r = /* @__PURE__ */ I(null), i = q(() => Y.trainingOverview), a = q(() => au(Y.generatedNegativePhrases, Y.session.raw_phrase || Y.phrase)), o = q(() => au(Y.autoForm.generated_negative_phrases, Y.autoForm.wake_phrase)), s = q(() => {
			let e = i.value?.speech;
			if (!e || !(e.target || e.accepted)) return null;
			let t = e.accepted.toLocaleString();
			return {
				...e,
				countLabel: e.target ? `${t} / ${e.target.toLocaleString()}` : t
			};
		}), c = /* @__PURE__ */ I(!0), l = /* @__PURE__ */ I(""), u = /* @__PURE__ */ I(""), d = /* @__PURE__ */ I(!1), f = [
			{
				id: "home",
				label: "Start",
				icon: "home"
			},
			{
				id: "firmware",
				label: "Wake words",
				icon: "wave"
			},
			{
				id: "captured",
				label: "Captures",
				icon: "inbox"
			},
			{
				id: "auto",
				label: "Auto training",
				icon: "refresh"
			}
		], p = q(() => Y.wakeWordLibrary.find((e) => e.safe_word === Y.selectedWord)), m = q(() => [
			...Y.trainMicroWakeWord ? ["MicroWakeWord"] : [],
			...Y.trainOpenWakeWord ? ["openWakeWord"] : [],
			...Y.trainNanoWakeWordCnn ? ["NanoWakeWord CNN"] : [],
			...Y.trainNanoWakeWordGru ? ["NanoWakeWord GRU"] : []
		]), h = q(() => {
			let e = String(Y.training.safe_word || Y.training.summary?.safe_word || ""), t = Y.wakeWordLibrary.find((t) => t.safe_word === e)?.phrase;
			return (Y.training.running ? t || Y.session.raw_phrase : Y.training.summary?.wake_word || t) || e || Y.session.raw_phrase || "Wake word";
		}), g = q(() => {
			let e = Y.samplePage[Y.sampleBucket];
			return vl.value.slice(e * qg, (e + 1) * qg);
		}), _ = q(() => Math.max(1, Math.ceil(vl.value.length / qg))), v = q(() => Y.auto.state || {}), y = q(() => Y.auto.runtime || {}), b = q(() => {
			let e = v.value, t = [];
			return e.last_review_result && t.push(`Last review: ${String(e.last_review_result).replaceAll("_", " ")}`), e.last_review_file && t.push(String(e.last_review_file)), e.last_review_transcript && t.push(`STT: “${e.last_review_transcript}”`), e.last_review_error && t.push(`Error: ${e.last_review_error}`), e.last_stt_engine && t.push(`STT engine: ${String(e.last_stt_engine).replaceAll("_", " ")}`), e.last_notify_at && t.push(e.last_notify_error ? `Publish failed: ${e.last_notify_error}` : `Wake word published ${Cu(e.last_notify_at)}`), t.join(" · ") || "No automatic review has run yet.";
		}), x = q(() => Y.training.running ? {
			text: "Training running",
			tone: "warning"
		} : Y.training.exit_code === 0 ? {
			text: "Training finished",
			tone: "success"
		} : Y.training.exit_code === null ? {
			text: "Not started",
			tone: "neutral"
		} : {
			text: `Exit ${Y.training.exit_code}`,
			tone: "error"
		}), S = q(() => y.value.review_running ? {
			text: `Transcribing ${y.value.review_file || "wake"}`,
			tone: "warning"
		} : Y.training.running && Y.auto.config?.enabled ? {
			text: "Training running",
			tone: "warning"
		} : Y.auto.config?.enabled ? {
			text: "Enabled",
			tone: "success"
		} : {
			text: "Disabled",
			tone: "neutral"
		}), C = q(() => Y.training.log_lines?.length ? Y.training.log_lines : ["No training output yet."]), w = q(() => Y.training.progress || null), ee = q(() => {
			let e = String(w.value?.stage || "pipeline").split(":", 1)[0];
			return {
				starting: "Getting ready",
				datasets: "Training data",
				tts: "Speech generation",
				features: "Feature building",
				model: "Model training",
				boundary: "Wake boundary",
				calibration: "Calibration",
				package: "Packaging",
				openwakeword: "openWakeWord",
				nanowakeword: "NanoWakeWord",
				complete: "Finished",
				failed: "Needs attention",
				worker: i.value?.stages.find((e) => e.status === "running")?.title || "Current task",
				pipeline: "Live pipeline"
			}[e] || e.replaceAll("-", " ");
		}), T = q(() => {
			let e = w.value?.percent;
			if (e == null) return null;
			let t = Number(e);
			return Number.isFinite(t) ? Math.max(0, Math.min(100, t)) : null;
		}), E = q(() => {
			let e = w.value;
			if (!e) return [];
			let t = [], n = Number(e.current), r = Number(e.total), i = String(e.unit || "items");
			return Number.isFinite(n) && Number.isFinite(r) && r > 0 ? t.push(`${Math.round(n).toLocaleString()} / ${Math.round(r).toLocaleString()} ${i}`) : Number.isFinite(n) && n > 0 && t.push(`${Math.round(n).toLocaleString()} ${i}`), e.elapsed && t.push(`Elapsed ${e.elapsed}`), e.eta && t.push(`About ${e.eta} left`), e.rate_text ? t.push(String(e.rate_text)) : Number(e.rate) > 0 && t.push(`${Number(e.rate).toLocaleString()} ${i}/sec`), t;
		}), D = q(() => {
			let e = Y.training.summary, t = e?.models || [];
			return e?.wake_verifier ? [...t, e.wake_verifier] : t;
		}), te = q(() => (Array.isArray(Y.training.summary?.models) ? Y.training.summary.models : []).find((e) => e.failure_kind === "quality_rejected" && String(e.id || "").startsWith("nano_"))), O = q(() => Y.wakeWordLibrary.find((e) => e.safe_word === Y.session.safe_word)), ne = q(() => {
			let e = /* @__PURE__ */ new Map();
			for (let t of Y.managedData.items || []) {
				let n = e.get(t.category) || [];
				n.push(t), e.set(t.category, n);
			}
			return Array.from(e, ([e, t]) => ({
				name: e,
				items: t
			}));
		}), k = q(() => Y.trainNanoWakeWordCnn || Y.trainNanoWakeWordGru), A = q(() => Y.autoForm.train_nanowakeword_cnn || Y.autoForm.train_nanowakeword_gru), re = q(() => [
			...Y.trainMicroWakeWord ? ["MWW"] : [],
			...Y.trainOpenWakeWord ? ["OWW"] : [],
			...k.value ? ["NWW"] : []
		]), j = q(() => [
			...Y.autoForm.train_microwakeword ? ["MWW"] : [],
			...Y.autoForm.train_openwakeword ? ["OWW"] : [],
			...A.value ? ["NWW"] : []
		]);
		Nn([() => Y.language, () => Y.ttsMode], Ol), Nn([
			() => Y.activeView,
			() => Y.wizardStep,
			() => Y.session.safe_word,
			() => Y.session.language
		], ([e, t, n]) => {
			e === "trainer" && t >= 2 && n && lu({ automatic: !0 });
		}), Nn(() => Y.toast.serial, () => window.setTimeout(() => {
			Y.toast.message = "";
		}, 4500)), Nn(C, async () => {
			c.value && (await hn(), c.value && n.value && (n.value.scrollTop = n.value.scrollHeight));
		}), Nn(() => Y.activeView, async (e) => {
			await hn(), window.scrollTo(0, 0), e === "training" && oe();
		}), Nn(() => Y.consoleOpen, async (e) => {
			await hn(), e && r.value && !r.value.open ? (r.value.showModal(), oe()) : e || r.value?.close();
		}), Dr(() => {
			xu(), document.addEventListener("keydown", ie);
		}), Ar(() => {
			Su(), document.removeEventListener("keydown", ie);
		});
		function ie(e) {
			e.key === "Escape" && (Y.taterLinkOpen = !1, Y.trimItem = null);
		}
		function ae() {
			let e = n.value;
			if (!e) return;
			let t = e.scrollHeight - e.clientHeight - e.scrollTop;
			c.value = t <= 32;
		}
		function oe() {
			let e = n.value;
			e && (c.value = !0, e.scrollTop = e.scrollHeight);
		}
		function se(e) {
			Y.activeView = e, document.querySelectorAll("details.workspace-more[open]").forEach((e) => e.removeAttribute("open")), (e === "home" ? Gl(!0, !0) : e === "auto" ? zl(!1) : e === "captured" ? Al() : e === "samples" ? kl() : e === "firmware" ? Promise.all([Wl(), Gl()]) : e === "data" ? Xl() : Promise.resolve()).catch((e) => Q(e instanceof Error ? e.message : "Refresh failed.", "error"));
		}
		function le(e) {
			Y.sampleBucket = e;
		}
		function ue(e, t) {
			Y.trimBucket = t, Y.trimItem = e;
		}
		function de() {
			k.value ? (Y.trainNanoWakeWordCnn = !1, Y.trainNanoWakeWordGru = !1) : Y.trainNanoWakeWordCnn = !0;
		}
		function fe() {
			A.value ? (Y.autoForm.train_nanowakeword_cnn = !1, Y.autoForm.train_nanowakeword_gru = !1) : Y.autoForm.train_nanowakeword_cnn = !0;
		}
		function pe() {
			l.value = Y.autoForm.tater_url || "http://127.0.0.1:8501", u.value = "", d.value = !1, Y.taterLinkOpen = !0, hn(() => document.querySelector("#pairing-code")?.focus());
		}
		function me() {
			let e = u.value.toUpperCase().replace(/[^A-Z0-9]/g, "").slice(0, 8);
			u.value = e.length > 4 ? `${e.slice(0, 4)}-${e.slice(4)}` : e;
		}
		async function he() {
			if (!l.value.trim() || !u.value.trim()) {
				Q("Tater address and pairing code are required.", "warning");
				return;
			}
			d.value = await Hl(l.value, u.value);
		}
		function ge(e) {
			let t = [];
			return e.source_device && t.push(String(e.source_device)), e.wake_word && t.push(String(e.wake_word)), e.max_probability !== null && e.max_probability !== void 0 && t.push(`max ${e.max_probability}`), e.average_probability !== null && e.average_probability !== void 0 && t.push(`avg ${e.average_probability}`), e.detection_profile && t.push(`profile ${String(e.detection_profile).replaceAll("_", " ")}`), e.auto_review_status && t.push(`auto ${String(e.auto_review_status).replaceAll("_", " ")}`), e.vad_max_probability !== null && e.vad_max_probability !== void 0 && t.push(`VAD ${e.vad_max_probability}`), t;
		}
		function _e(e) {
			let t = [];
			e.original_name && e.original_name !== e.saved_as && t.push(`From ${e.original_name}`);
			let n = Cu(e.reviewed_at || e.received_at || e.created_at);
			return n && t.push(`Saved ${n}`), e.message && t.push(String(e.message)), e.auto_negative && t.push("Auto-reviewed false positive"), e.auto_positive && t.push("Auto-promoted close miss"), t.join(" · ") || "Training sample";
		}
		function ve(e) {
			let t = e.trim().toLowerCase();
			return /^(✓|✅)|success|finished/.test(t) ? "success" : /^(✗|❌)|error|failed|traceback/.test(t) ? "error" : /^(⚠|warning)/.test(t) ? "warning" : /^={4,}|^-----|^=====/.test(t) ? "heading" : "";
		}
		function ye(e) {
			Y.selectedWord = e.safe_word, Y.activeView = "word";
		}
		async function be() {
			if (Y.training.running || X("session")) {
				Q("Wait for the active training run before creating another word.", "warning");
				return;
			}
			Y.session.safe_word && (await El(), Y.session.safe_word) || (Y.phrase = "", Y.selectedWord = "", Y.wizardRetrain = !1, Y.wizardStep = 0, Y.activeView = "trainer");
		}
		async function xe(e) {
			return Y.session.safe_word === e.safe_word ? !0 : Y.training.running ? (Q("Wait for training before changing the recording workspace.", "warning"), !1) : Y.session.safe_word && (await El(), Y.session.safe_word) ? !1 : (await Kl(e), Y.session.safe_word === e.safe_word);
		}
		async function Se(e) {
			await xe(e) && (Y.selectedWord = e.safe_word, Y.wizardRetrain = !0, Y.wizardStep = 2, Y.activeView = "trainer");
		}
		async function Ce(e) {
			await xe(e) && (Y.selectedWord = e.safe_word, se("samples"));
		}
		async function we() {
			if (!Y.session.safe_word) {
				let e = Y.wakeWordLibrary.find((e) => e.phrase.trim().toLocaleLowerCase() === Y.phrase.trim().toLocaleLowerCase());
				if (e) {
					ye(e), Q("This phrase is already saved. Open its results or train a new version.", "warning");
					return;
				}
				if (await Tl(), !Y.session.safe_word) return;
			}
			await kl(!0), Y.wizardStep = 1;
		}
		async function P() {
			await El(), Y.session.safe_word || (Y.wizardStep = 0);
		}
		function Te() {
			let e = String(Y.training.safe_word || Y.training.summary?.safe_word || Y.session.safe_word || ""), t = Y.wakeWordLibrary.find((t) => t.safe_word === e);
			t ? ye(t) : se("firmware");
		}
		return (e, y) => (V(), H("div", Pf, [
			U("header", Ff, [U("div", If, [U("picture", { class: "tater-brand-symbol" }, [U("source", {
				media: "(prefers-color-scheme: light)",
				srcset: Kg
			}), U("img", {
				class: "tater-brand-logo",
				src: Gg,
				alt: "Tater",
				width: "112",
				height: "56"
			})]), U("div", null, [y[75] ||= U("h1", null, "Wake Word Trainer", -1), U("div", Lf, [
				U("span", null, N("NVIDIA · Docker / CUDA"), 1),
				U("small", null, N("v49.8")),
				U("small", { title: L(Y).liveState === "live" ? "Updates arrive automatically" : "Updates retry automatically when the connection returns" }, N({
					live: "Live",
					connecting: "Connecting…",
					reconnecting: "Reconnecting…",
					polling: "Auto refresh",
					paused: "Paused"
				}[L(Y).liveState]), 9, Rf)
			])])]), U("nav", zf, [
				(V(), H(B, null, z(f, (e) => U("button", {
					key: e.id,
					type: "button",
					"aria-current": L(Y).activeView === e.id || e.id === "firmware" && L(Y).activeView === "word" ? "page" : void 0,
					onClick: (t) => se(e.id)
				}, [
					W(J, { name: e.icon }, null, 8, ["name"]),
					G(N(e.label), 1),
					e.id === "captured" && L(Y).captured.captured_count ? (V(), H("span", Vf, N(L(Y).captured.captured_count), 1)) : K("", !0)
				], 8, Bf)), 64)),
				L(_l) ? (V(), H("button", {
					key: 0,
					type: "button",
					"aria-current": L(Y).activeView === "training" ? "page" : void 0,
					onClick: y[0] ||= (e) => se("training")
				}, [W(J, { name: "activity" }), y[76] ||= G("Training", -1)], 8, Hf)) : K("", !0),
				U("details", Uf, [y[77] ||= U("summary", null, "More", -1), U("div", null, [
					L(Y).session.safe_word ? (V(), H("button", {
						key: 0,
						type: "button",
						onClick: y[1] ||= (e) => se("trainer")
					}, "Resume setup · " + N(L(Y).session.raw_phrase), 1)) : K("", !0),
					U("button", {
						type: "button",
						onClick: y[2] ||= (e) => se("samples")
					}, "Samples"),
					U("button", {
						type: "button",
						onClick: y[3] ||= (e) => se("data")
					}, "Data & storage"),
					U("button", {
						type: "button",
						onClick: y[4] ||= (e) => se("community")
					}, "Community training"),
					U("button", {
						type: "button",
						onClick: y[5] ||= (e) => L(Y).pocketSetupOpen = !0
					}, "Pocket setup"),
					U("button", {
						type: "button",
						onClick: pe
					}, N(L(yl) ? "Tater connection" : "Link Tater"), 1)
				])])
			])]),
			L(Y).training.running && L(Y).activeView !== "training" ? (V(), H("div", Wf, [U("span", Gf, [
				W(J, { name: "activity" }),
				G("Training “" + N(h.value) + "” · " + N(ee.value), 1),
				T.value === null ? K("", !0) : (V(), H(B, { key: 0 }, [G(" · " + N(T.value.toFixed(1)) + "%", 1)], 64))
			]), U("button", {
				type: "button",
				onClick: y[6] ||= (e) => se("training")
			}, [y[78] ||= G("Open training", -1), W(J, { name: "external" })])])) : K("", !0),
			U("main", Kf, [L(Y).initialized ? (V(), H(B, { key: 1 }, [
				W(tl, {
					open: L(Y).pocketSetupOpen,
					"onUpdate:open": y[7] ||= (e) => L(Y).pocketSetupOpen = e,
					"show-banner": (L(Y).activeView === "home" || L(Y).activeView === "trainer") && L(Y).ttsMode !== "piper" && [
						"en",
						"fr",
						"de",
						"it",
						"pt",
						"es"
					].includes(L(Y).language),
					language: L(Y).activeView === "community" ? "en" : [
						"en",
						"fr",
						"de",
						"it",
						"pt",
						"es"
					].includes(L(Y).language) ? L(Y).language : "en"
				}, null, 8, [
					"open",
					"show-banner",
					"language"
				]),
				L(Y).activeView === "community" ? (V(), aa(Lc, {
					key: 0,
					onPocket: y[8] ||= (e) => L(Y).pocketSetupOpen = !0
				})) : K("", !0),
				L(Y).activeView === "trainer" ? (V(), H(B, { key: 1 }, [
					U("button", {
						type: "button",
						class: "workspace-back",
						onClick: y[9] ||= (e) => L(Y).activeView = "home"
					}, [W(J, { name: "back" }), y[80] ||= G("Back to start", -1)]),
					U("header", Jf, [U("div", null, [
						U("span", Yf, N(L(Y).wizardRetrain ? "Improve an existing word" : "New wake word"), 1),
						U("h2", null, N(L(Y).wizardRetrain ? `Train a new version of “${L(Y).phrase}”` : "Create a wake word"), 1),
						y[81] ||= U("p", null, "Phrase → recordings → models → review.", -1)
					]), L(Y).session.safe_word ? (V(), H("span", Xf, N(L(Y).session.raw_phrase), 1)) : K("", !0)]),
					U("div", Zf, [(V(), H(B, null, z([
						"Phrase",
						"Recordings",
						"Models",
						"Review"
					], (e, t) => U("button", {
						key: e,
						type: "button",
						"aria-current": L(Y).wizardStep === t ? "step" : void 0,
						disabled: t > 0 && !L(Y).session.safe_word || t === 3 && !m.value.length,
						onClick: (e) => L(Y).wizardStep = t
					}, [U("b", null, N(t < L(Y).wizardStep ? "✓" : t + 1), 1), G(N(e), 1)], 8, Qf)), 64))])
				], 64)) : K("", !0),
				L(Y).activeView === "home" ? (V(), aa(id, {
					key: 2,
					onCreate: be,
					onOpen: ye,
					onBrowse: y[10] ||= (e) => se("firmware")
				})) : L(Y).activeView === "firmware" || L(Y).activeView === "word" && !p.value ? (V(), aa(id, {
					key: 3,
					library: "",
					onCreate: be,
					onOpen: ye
				})) : L(Y).activeView === "word" && p.value ? (V(), aa(Nf, {
					key: 4,
					word: p.value,
					onRetrain: Se,
					onRecordings: Ce
				}, null, 8, ["word"])) : L(Y).activeView === "training" ? (V(), H(B, { key: 5 }, [
					U("button", {
						type: "button",
						class: "workspace-back",
						onClick: Te
					}, [W(J, { name: "back" }), y[82] ||= G("Back to wake word", -1)]),
					U("header", $f, [U("div", null, [
						y[83] ||= U("span", { class: "eyebrow" }, "Training workspace", -1),
						U("h2", null, N(L(Y).training.running ? "Training" : "Training results for") + " “" + N(h.value) + "”", 1),
						U("p", null, N(L(Y).training.running ? "The current published version and its JSON links stay available while this run trains." : "Review the report, view saved results, or train another version."), 1)
					]), U("span", { class: M(["pill", x.value.tone]) }, N(x.value.text), 3)]),
					U("div", ep, [U("section", tp, [
						U("header", np, [U("div", null, [y[84] ||= U("h3", null, "Training pipeline", -1), i.value?.stages.length ? (V(), H("p", rp, [G(N(i.value.completed) + " of " + N(i.value.stages.length) + " stages done", 1), L(Y).training.running ? (V(), H(B, { key: 0 }, [G(" · " + N(i.value.remaining) + " waiting", 1)], 64)) : K("", !0)])) : (V(), H("p", ip, "Loading the overall training stages…"))]), U("button", {
							type: "button",
							onClick: y[11] ||= (e) => L(Y).consoleOpen = !0
						}, [W(J, { name: "file" }), y[85] ||= G("View log", -1)])]),
						s.value && !s.value.complete ? (V(), H("div", ap, [
							U("div", op, [y[86] ||= U("span", null, "Accepted wake-word samples", -1), U("strong", null, N(s.value.countLabel), 1)]),
							s.value.percent === null ? K("", !0) : (V(), H("div", {
								key: 0,
								class: "console-progress-track",
								role: "progressbar",
								"aria-label": "Accepted wake-word samples",
								"aria-valuenow": s.value.accepted,
								"aria-valuemax": s.value.target ?? void 0,
								"aria-valuemin": "0"
							}, [U("i", { style: ce({ width: `${s.value.percent}%` }) }, null, 4)], 8, sp)),
							y[87] ||= U("small", null, "Clips count after passing speech and audio checks. Rejected clips are replaced.", -1)
						])) : K("", !0),
						w.value ? (V(), H("div", {
							key: 1,
							class: M(["console-progress", {
								indeterminate: T.value === null && !["complete", "failed"].includes(w.value.status || ""),
								complete: w.value.status === "complete",
								failed: w.value.status === "failed"
							}])
						}, [
							U("div", cp, [U("div", null, [y[88] ||= U("span", null, "Current task progress", -1), U("strong", null, N(w.value.label || "Working…"), 1)]), U("b", null, N(w.value.status === "failed" ? "Failed" : w.value.status === "complete" ? "Done" : T.value === null ? "Working" : `${T.value.toFixed(1)}%`), 1)]),
							U("div", {
								class: "console-progress-track",
								role: "progressbar",
								"aria-label": "Current training task progress",
								"aria-valuenow": T.value ?? void 0,
								"aria-valuemin": "0",
								"aria-valuemax": "100"
							}, [U("i", { style: ce({ width: ["complete", "failed"].includes(w.value.status || "") ? "100%" : T.value === null ? "38%" : `${T.value}%` }) }, null, 4)], 8, lp),
							E.value.length ? (V(), H("div", up, [(V(!0), H(B, null, z(E.value, (e) => (V(), H("span", { key: e }, N(e), 1))), 128))])) : K("", !0)
						], 2)) : K("", !0),
						i.value?.stages.length ? (V(), H("div", dp, [(V(!0), H(B, null, z(i.value.stages, (e) => (V(), H("article", {
							key: e.stage,
							class: M(e.status),
							"aria-current": e.status === "running" ? "step" : void 0
						}, [
							W(J, { name: e.status === "complete" ? "check" : e.status === "running" ? "activity" : "circle" }, null, 8, ["name"]),
							U("div", null, [
								U("strong", null, N(e.title), 1),
								e.status === "running" || e.status === "failed" ? (V(), H("small", pp, N(e.label), 1)) : K("", !0),
								e.stage === "speech" && s.value?.complete ? (V(), H("small", mp, N(s.value.countLabel) + " accepted samples", 1)) : K("", !0)
							]),
							U("span", { class: M(["pill", e.status === "complete" ? "success" : e.status === "failed" ? "error" : ""]) }, N(e.status === "complete" ? "Done" : e.status === "failed" ? "Stopped" : e.status === "running" ? "Running" : "Waiting"), 3)
						], 10, fp))), 128))])) : K("", !0)
					]), U("aside", hp, [U("section", gp, [y[94] ||= U("h3", null, "This training run", -1), U("dl", _p, [
						U("div", null, [y[89] ||= U("dt", null, "Wake word", -1), U("dd", null, N(h.value), 1)]),
						U("div", null, [y[90] ||= U("dt", null, "Trainer", -1), U("dd", null, N("NVIDIA · Docker / CUDA"), 1)]),
						U("div", null, [y[91] ||= U("dt", null, "Recordings", -1), U("dd", null, N(L(pl)) + " personal · " + N(L(ml)) + " negatives", 1)]),
						L(Y).trainingTargets.length ? (V(), H("div", vp, [y[92] ||= U("dt", null, "Requested models", -1), U("dd", null, N(L(Y).trainingTargets.join(", ")), 1)])) : K("", !0),
						y[93] ||= U("div", null, [U("dt", null, "Published JSON"), U("dd", null, "Existing versions remain available")], -1)
					])]), y[95] ||= pa("<section class=\"panel\"><h3>When it is ready</h3><p class=\"workspace-note\">Validation results, a saved version, and its JSON links appear on the word’s page.</p><div class=\"row\"><span class=\"pill\">Bundle JSON</span><span class=\"pill\">ESPHome JSON with MicroWakeWord</span></div></section>", 1)])]),
					!L(Y).training.running && L(Y).training.summary?.models?.length ? (V(), H("section", yp, [U("header", null, [
						U("div", { class: M(["summary-mark", L(Y).training.summary.tone]) }, N(L(Y).training.summary.tone === "success" ? "✓" : L(Y).training.summary.tone === "error" ? "×" : "!"), 3),
						U("div", null, [
							y[96] ||= U("span", { class: "eyebrow" }, "Last completed run", -1),
							U("h4", null, N(L(Y).training.summary.wake_word), 1),
							U("p", null, [G(N(L(Y).training.summary.message), 1), L(Y).training.summary.completed_at ? (V(), H(B, { key: 0 }, [G(" · " + N(L(Cu)(L(Y).training.summary.completed_at)), 1)], 64)) : K("", !0)])
						]),
						U("span", { class: M(["pill", L(Y).training.summary.tone]) }, N(L(Y).training.summary.overall), 3)
					]), U("div", bp, [(V(!0), H(B, null, z(D.value, (e) => (V(), H("article", {
						key: e.id,
						class: M(e.tone)
					}, [
						U("header", null, [U("div", null, [U("span", null, N(e.id.replaceAll("_", " ")), 1), U("strong", null, N(e.label), 1)]), U("b", null, N(e.rating), 1)]),
						U("p", null, N(e.message), 1),
						e.metrics?.length ? (V(), H("div", xp, [(V(!0), H(B, null, z(e.metrics, (e) => (V(), H("span", { key: `${e.label}-${e.value}` }, [U("small", null, N(e.label), 1), U("strong", null, N(e.value), 1)]))), 128))])) : K("", !0)
					], 2))), 128))])])) : K("", !0),
					U("div", Sp, [L(Y).training.running ? (V(), H("button", {
						key: 0,
						type: "button",
						disabled: L(X)("session"),
						onClick: y[12] ||= (...e) => L(El) && L(El)(...e)
					}, [W(J, { name: "stop" }), y[97] ||= G("Stop training", -1)], 8, Cp)) : L(Y).session.safe_word ? (V(), H("button", {
						key: 1,
						type: "button",
						disabled: L(X)("session"),
						onClick: P
					}, "End setup session", 8, wp)) : (V(), H("span", Tp, "Every saved version stays in your library.")), U("button", {
						type: "button",
						class: "primary",
						onClick: Te
					}, [G(N(L(Y).training.running ? "View current word" : "View results & JSON"), 1), W(J, { name: "next" })])])
				], 64)) : L(Y).activeView === "trainer" && L(Y).wizardStep !== 1 ? (V(), H(B, { key: 6 }, [L(Y).wizardStep === 0 ? (V(), H("section", Ep, [
					U("header", Dp, [
						y[98] ||= U("div", { class: "number" }, "1", -1),
						y[99] ||= U("div", null, [U("h3", null, "Phrase + voice"), U("p", null, "The phrase and voice route lock while a session is active.")], -1),
						U("span", { class: M(["pill", L(Y).session.safe_word ? "success" : ""]) }, N(L(Y).session.safe_word ? `Session · ${L(Y).session.safe_word}` : "No session"), 3)
					]),
					U("div", Op, [
						U("label", kp, [y[100] ||= U("span", null, "Wake phrase", -1), R(U("input", {
							"onUpdate:modelValue": y[13] ||= (e) => L(Y).phrase = e,
							type: "text",
							placeholder: "e.g. \"hey tater\"",
							disabled: !!L(Y).session.safe_word || L(X)("session"),
							onKeyup: ls(we, ["enter"])
						}, null, 40, Ap), [[Qo, L(Y).phrase]])]),
						U("label", jp, [
							y[101] ||= U("span", null, "Language", -1),
							R(U("select", {
								"onUpdate:modelValue": y[14] ||= (e) => L(Y).language = e,
								disabled: !!L(Y).session.safe_word || L(X)("session")
							}, [(V(!0), H(B, null, z(L(Y).languages, (e) => (V(), H("option", {
								key: e.code,
								value: e.code
							}, N(e.label), 9, Np))), 128))], 8, Mp), [[ts, L(Y).language]]),
							U("small", null, N(L(gl)), 1)
						]),
						L(Y).language === "en" && L(Y).ttsMode !== "piper" ? (V(), H("label", Pp, [
							y[102] ||= U("span", null, "English accent emphasis", -1),
							R(U("select", {
								"onUpdate:modelValue": y[15] ||= (e) => L(Y).englishAccent = e,
								disabled: !!L(Y).session.safe_word || L(X)("session")
							}, [(V(!0), H(B, null, z(L(Y).englishAccents, (e) => (V(), H("option", {
								key: e.code,
								value: e.code
							}, N(e.label), 9, Ip))), 128))], 8, Fp), [[ts, L(Y).englishAccent]]),
							y[103] ||= U("small", null, "Designed voices emphasize this accent. Reference voices retain their original accents.", -1)
						])) : K("", !0),
						U("label", Lp, [
							y[104] ||= U("span", null, "TTS source", -1),
							R(U("select", {
								"onUpdate:modelValue": y[16] ||= (e) => L(Y).ttsMode = e,
								disabled: !!L(Y).session.safe_word || L(X)("session")
							}, [
								U("option", {
									value: "hybrid",
									disabled: !L(Y).languages.find((e) => e.code === L(Y).language)?.engines?.some((e) => e !== "piper")
								}, "Qwen + Pocket + Piper · recommended", 8, zp),
								U("option", {
									value: "piper_pocket",
									disabled: !L(Y).languages.find((e) => e.code === L(Y).language)?.engines?.includes("pocket")
								}, "Piper + Pocket · lightweight cloning", 8, Bp),
								U("option", {
									value: "piper",
									disabled: !L(Y).languages.find((e) => e.code === L(Y).language)?.engines?.includes("piper")
								}, "Piper only · legacy", 8, Vp)
							], 8, Rp), [[ts, L(Y).ttsMode]]),
							y[105] ||= U("small", null, "Models download once and stay cached.", -1)
						])
					]),
					L(Y).language === "en" && L(Y).ttsMode !== "piper" && L(Y).session.child_voice_mix !== "off" ? (V(), H("p", Hp, "English voices: 50% children, 10% teenagers, 40% adults. JIBO and SpeechOcean reference audio downloads once (about 3 GB) and stays in your data folder.")) : K("", !0),
					U("div", Up, [
						L(Y).session.safe_word ? (V(), H("button", {
							key: 1,
							type: "button",
							class: "button danger",
							disabled: L(X)("session"),
							onClick: P
						}, N(L(X)("session") ? "Stopping…" : L(Y).training.running ? "Stop training + end session" : "End setup session"), 9, Gp)) : (V(), H("button", {
							key: 0,
							type: "button",
							class: "button primary",
							disabled: L(X)("session") || !L(Y).phrase.trim(),
							onClick: we
						}, N(L(X)("session") ? "Starting…" : "Continue"), 9, Wp)),
						L(Y).session.safe_word ? (V(), H("button", {
							key: 2,
							type: "button",
							class: "primary",
							onClick: we
						}, "Continue to recordings")) : K("", !0),
						U("button", {
							type: "button",
							disabled: !L(Y).phrase.trim(),
							onClick: y[17] ||= (...e) => L(Dl) && L(Dl)(...e)
						}, "System preview", 8, Kp)
					])
				])) : L(Y).wizardStep === 2 ? (V(), H("section", qp, [
					U("header", Jp, [
						y[106] ||= U("div", { class: "number" }, "3", -1),
						y[107] ||= U("div", null, [U("h3", null, "Train wake word"), U("p", null, "Personal positives and reviewed false-wake negatives are automatically included.")], -1),
						U("span", { class: M(["pill", x.value.tone]) }, N(x.value.text), 3)
					]),
					U("div", Yp, [
						U("article", null, [y[108] ||= U("span", null, "Positive samples", -1), U("strong", null, N(L(pl)), 1)]),
						U("article", null, [y[109] ||= U("span", null, "Negative samples", -1), U("strong", null, N(L(ml)), 1)]),
						y[110] ||= U("article", null, [U("span", null, "Training format"), U("strong", { class: "format-value" }, "16 kHz · mono · WAV")], -1)
					]),
					U("div", Xp, [
						U("div", Zp, [
							U("button", {
								type: "button",
								class: M(["model-choice", { active: L(Y).trainMicroWakeWord }]),
								"aria-pressed": L(Y).trainMicroWakeWord,
								onClick: y[18] ||= (e) => L(Y).trainMicroWakeWord = !L(Y).trainMicroWakeWord
							}, [...y[111] ||= [
								U("i", null, "MWW", -1),
								U("span", null, [U("strong", null, "MicroWakeWord"), U("small", null, "TFLite for ESP32 satellites and ESPHome.")], -1),
								U("b", null, "✓", -1)
							]], 10, Qp),
							U("button", {
								type: "button",
								class: M(["model-choice", { active: L(Y).trainOpenWakeWord }]),
								"aria-pressed": L(Y).trainOpenWakeWord,
								onClick: y[19] ||= (e) => L(Y).trainOpenWakeWord = !L(Y).trainOpenWakeWord
							}, [...y[112] ||= [
								U("i", null, "OWW", -1),
								U("span", null, [U("strong", null, "openWakeWord"), U("small", null, "ONNX for satellites with OWW support.")], -1),
								U("b", null, "✓", -1)
							]], 10, $p),
							U("button", {
								type: "button",
								class: M(["model-choice", { active: k.value }]),
								"aria-pressed": k.value,
								onClick: de
							}, [...y[113] ||= [
								U("i", null, "NWW", -1),
								U("span", null, [U("strong", null, "NanoWakeWord"), U("small", null, "ONNX with selectable CNN and GRU builds.")], -1),
								U("b", null, "✓", -1)
							]], 10, em)
						]),
						k.value ? (V(), H("div", tm, [U("div", nm, [y[114] ||= U("div", null, [U("strong", null, "NanoWakeWord architectures"), U("small", null, "Select either architecture or train both.")], -1), U("span", null, N(L(Y).trainNanoWakeWordCnn && L(Y).trainNanoWakeWordGru ? "2 selected" : "1 selected"), 1)]), U("div", rm, [U("button", {
							type: "button",
							class: M(["architecture-choice", { active: L(Y).trainNanoWakeWordCnn }]),
							"aria-pressed": L(Y).trainNanoWakeWordCnn,
							onClick: y[20] ||= (e) => L(Y).trainNanoWakeWordCnn = !L(Y).trainNanoWakeWordCnn
						}, [...y[115] ||= [
							U("i", null, "CNN", -1),
							U("span", null, [U("strong", null, "CNN"), U("small", null, "Recommended default with stronger recall.")], -1),
							U("b", null, "✓", -1)
						]], 10, im), U("button", {
							type: "button",
							class: M(["architecture-choice", { active: L(Y).trainNanoWakeWordGru }]),
							"aria-pressed": L(Y).trainNanoWakeWordGru,
							onClick: y[21] ||= (e) => L(Y).trainNanoWakeWordGru = !L(Y).trainNanoWakeWordGru
						}, [...y[116] ||= [
							U("i", null, "GRU", -1),
							U("span", null, [U("strong", null, "GRU"), U("small", null, "Recurrent model tuned for fewer false triggers.")], -1),
							U("b", null, "✓", -1)
						]], 10, am)])])) : K("", !0),
						re.value.length ? (V(), H("section", om, [
							U("header", sm, [
								y[117] ||= U("div", { class: "hard-negative-icon" }, "−", -1),
								y[118] ||= U("div", null, [
									U("span", { class: "eyebrow" }, "Optional precision tuning"),
									U("strong", null, "Hard negative training"),
									U("small", null, "Teach the selected models which similar-sounding phrases must not wake the assistant.")
								], -1),
								U("b", null, N(a.value) + " / " + N(L(3)) + " phrases", 1)
							]),
							U("div", cm, [y[119] ||= U("span", null, "Applied to", -1), (V(), H(B, null, z([
								"MWW",
								"OWW",
								"NWW"
							], (e) => U("i", {
								key: e,
								class: M({ active: re.value.includes(e) })
							}, N(e), 3)), 64))]),
							U("label", lm, [
								y[120] ||= U("span", null, "Phrases to reject", -1),
								R(U("textarea", {
									"onUpdate:modelValue": y[22] ||= (e) => L(Y).generatedNegativePhrases = e,
									rows: "3",
									placeholder: "One phrase per line",
									"aria-invalid": a.value > L(3)
								}, null, 8, um), [[Qo, L(Y).generatedNegativePhrases]]),
								a.value > L(3) ? (V(), H("small", dm, "Choose up to " + N(L(3)) + " phrases to reject.", 1)) : (V(), H("small", fm, "Up to " + N(L(3)) + " phrases, one per line. Each selected engine synthesizes and validates these near-misses alongside reviewed recordings.", 1))
							]),
							L(su)(L(Y).session.language || L(Y).language) ? (V(), H("div", pm, [U("button", {
								type: "button",
								disabled: !(L(Y).session.raw_phrase || L(Y).phrase).trim() || a.value >= L(3) || L(X)("suggest-rejects"),
								onClick: y[23] ||= (e) => L(lu)()
							}, N(L(X)("suggest-rejects") ? "Finding sound-alikes…" : "Add sound-alikes"), 9, mm)])) : K("", !0),
							y[121] ||= U("footer", null, [U("span", null, "Unchanged phrases reuse their cached audio on later runs."), U("strong", null, "The actual wake phrase is ignored automatically.")], -1)
						])) : K("", !0)
					]),
					U("div", hm, [U("button", {
						type: "button",
						onClick: y[24] ||= (e) => L(Y).wizardStep = 1
					}, "Back to recordings"), U("button", {
						type: "button",
						class: "primary",
						disabled: !L(Y).session.safe_word || !m.value.length || L(Y).training.running || L(X)("suggest-rejects"),
						onClick: y[25] ||= (e) => L(Y).wizardStep = 3
					}, [y[122] ||= G("Review training", -1), W(J, { name: "next" })], 8, gm)]),
					U("details", _m, [y[123] ||= U("summary", null, "Additional training actions", -1), U("div", vm, [
						U("button", {
							type: "button",
							class: "boundary-button",
							disabled: !O.value?.boundary_only_ready || L(Y).training.running || L(X)("boundary-start"),
							onClick: y[26] ||= (...e) => L(du) && L(du)(...e)
						}, N(L(X)("boundary-start") ? "Starting boundary…" : "Retrain boundary only"), 9, ym),
						K("", !0),
						te.value ? (V(), H("button", {
							key: 1,
							type: "button",
							disabled: L(Y).training.running || L(X)("nww-revalidate"),
							onClick: y[28] ||= (e) => L(fu)(String(te.value.id || "").replace("nano_", ""), String(L(Y).session.safe_word || ""))
						}, N(L(X)("nww-revalidate") ? "Checking NWW…" : `Revalidate ${String(te.value.label || "NWW")} candidate`), 9, bm)) : K("", !0)
					])])
				])) : (V(), H("section", xm, [
					U("h3", null, "Ready to train “" + N(L(Y).phrase) + "”", 1),
					U("dl", Sm, [
						y[124] ||= U("dt", null, "Language", -1),
						U("dd", null, N(L(Y).languages.find((e) => e.code === L(Y).language)?.label || L(Y).language), 1),
						y[125] ||= U("dt", null, "Voice generation", -1),
						U("dd", null, N(L(gl)), 1),
						y[126] ||= U("dt", null, "English accent", -1),
						U("dd", null, N(L(Y).englishAccents.find((e) => e.code === L(Y).englishAccent)?.label || L(Y).englishAccent), 1),
						y[127] ||= U("dt", null, "Recordings", -1),
						U("dd", null, N(L(pl)) + " personal · " + N(L(ml)) + " reviewed negatives · generated voices included", 1),
						y[128] ||= U("dt", null, "Models", -1),
						U("dd", null, N(m.value.join(", ")), 1),
						y[129] ||= U("dt", null, "Phrases to reject", -1),
						U("dd", null, N(a.value) + " of " + N(L(3)) + " configured", 1),
						y[130] ||= U("dt", null, "Your results", -1),
						y[131] ||= U("dd", null, "Saved validation report, version history, bundle JSON, and ESPHome JSON when MicroWakeWord is included.", -1)
					]),
					y[133] ||= U("p", { class: "workspace-note" }, "Earlier saved versions and their JSON links stay available throughout training.", -1),
					U("div", Cm, [U("button", {
						type: "button",
						onClick: y[29] ||= (e) => L(Y).wizardStep = 2
					}, "Back to models"), U("button", {
						type: "button",
						class: "primary",
						disabled: L(Y).training.running || L(X)("training-start") || L(X)("suggest-rejects") || !L(Y).session.safe_word || a.value > L(3),
						onClick: y[30] ||= (...e) => L(uu) && L(uu)(...e)
					}, [W(J, { name: "activity" }), y[132] ||= G("Start training", -1)], 8, wm)])
				]))], 64)) : L(Y).activeView === "auto" ? (V(), H(B, { key: 7 }, [
					U("section", Tm, [y[134] ||= U("div", null, [
						U("span", { class: "eyebrow" }, "False-positive loop"),
						U("h2", null, "Auto Training"),
						U("p", null, "Transcribe captures, sort negatives, recover close misses, retrain on schedule, and publish through Tater.")
					], -1), U("span", { class: M(["pill hero-pill", S.value.tone]) }, N(S.value.text), 3)]),
					U("section", Em, [
						y[144] ||= U("header", { class: "panel-head" }, [U("div", { class: "number" }, "1"), U("div", null, [U("h3", null, "Review rules"), U("p", null, "Conservative local STT keeps uncertain clips in the manual inbox.")])], -1),
						U("div", Dm, [
							U("label", null, [R(U("input", {
								"onUpdate:modelValue": y[31] ||= (e) => L(Y).autoForm.enabled = e,
								type: "checkbox"
							}, null, 512), [[$o, L(Y).autoForm.enabled]]), y[135] ||= U("span", null, [U("strong", null, "Enable Auto Training"), U("small", null, "Queue eligible wake triggers for local transcription.")], -1)]),
							U("label", null, [R(U("input", {
								"onUpdate:modelValue": y[32] ||= (e) => L(Y).autoForm.delete_confirmed_wakes = e,
								type: "checkbox"
							}, null, 512), [[$o, L(Y).autoForm.delete_confirmed_wakes]]), y[136] ||= U("span", null, [U("strong", null, "Delete confirmed good wakes"), U("small", null, "Remove normal triggers when STT confirms the phrase.")], -1)]),
							U("label", null, [R(U("input", {
								"onUpdate:modelValue": y[33] ||= (e) => L(Y).autoForm.promote_close_misses = e,
								type: "checkbox"
							}, null, 512), [[$o, L(Y).autoForm.promote_close_misses]]), y[137] ||= U("span", null, [U("strong", null, "Promote confirmed close misses"), U("small", null, "Move verified close misses into positive samples.")], -1)])
						]),
						U("div", Om, [
							U("label", km, [y[138] ||= U("span", null, "Wake phrase", -1), R(U("input", {
								"onUpdate:modelValue": y[34] ||= (e) => L(Y).autoForm.wake_phrase = e,
								type: "text"
							}, null, 512), [[Qo, L(Y).autoForm.wake_phrase]])]),
							U("label", Am, [y[139] ||= U("span", null, "STT language", -1), R(U("input", {
								"onUpdate:modelValue": y[35] ||= (e) => L(Y).autoForm.language = e,
								type: "text"
							}, null, 512), [[Qo, L(Y).autoForm.language]])]),
							String(L(Y).autoForm.language).toLowerCase().startsWith("en") ? (V(), H("label", jm, [
								y[140] ||= U("span", null, "English accent emphasis", -1),
								R(U("select", { "onUpdate:modelValue": y[36] ||= (e) => L(Y).autoForm.english_accent = e }, [(V(!0), H(B, null, z(L(Y).englishAccents, (e) => (V(), H("option", {
									key: e.code,
									value: e.code
								}, N(e.label), 9, Mm))), 128))], 512), [[ts, L(Y).autoForm.english_accent]]),
								y[141] ||= U("small", null, "Used when Auto Training needs to regenerate English TTS.", -1)
							])) : K("", !0),
							U("label", Nm, [
								y[142] ||= U("span", null, "STT engine", -1),
								R(U("select", { "onUpdate:modelValue": y[37] ||= (e) => L(Y).autoForm.stt_engine = e }, [(V(!0), H(B, null, z(L(bl), (e) => (V(), H("option", {
									key: e.id || e.value,
									value: e.id || e.value
								}, N(e.label || e.name || e.id), 9, Pm))), 128))], 512), [[ts, L(Y).autoForm.stt_engine]]),
								U("small", null, N(L(bl).find((e) => (e.id || e.value) === L(Y).autoForm.stt_engine)?.description || "Runs locally on this trainer."), 1)
							]),
							U("label", Fm, [y[143] ||= U("span", null, "Minimum transcript characters", -1), R(U("input", {
								"onUpdate:modelValue": y[38] ||= (e) => L(Y).autoForm.minimum_transcript_chars = e,
								min: "1",
								max: "100",
								type: "number"
							}, null, 512), [[
								Qo,
								L(Y).autoForm.minimum_transcript_chars,
								void 0,
								{ number: !0 }
							]])])
						])
					]),
					U("section", Im, [
						y[163] ||= U("header", { class: "panel-head" }, [U("div", { class: "number" }, "2"), U("div", null, [U("h3", null, "Training schedule"), U("p", null, "A run starts only after enough newly reviewed negatives accumulate.")])], -1),
						U("div", Lm, [U("label", Rm, [y[146] ||= U("span", null, "Run training", -1), R(U("select", { "onUpdate:modelValue": y[39] ||= (e) => L(Y).autoForm.schedule_hours = e }, [...y[145] ||= [
							U("option", { value: 0 }, "Manually only", -1),
							U("option", { value: 6 }, "Every 6 hours", -1),
							U("option", { value: 12 }, "Every 12 hours", -1),
							U("option", { value: 24 }, "Every day", -1),
							U("option", { value: 48 }, "Every 2 days", -1),
							U("option", { value: 168 }, "Every week", -1)
						]], 512), [[
							ts,
							L(Y).autoForm.schedule_hours,
							void 0,
							{ number: !0 }
						]])]), U("label", zm, [y[147] ||= U("span", null, "Minimum new negatives", -1), R(U("input", {
							"onUpdate:modelValue": y[40] ||= (e) => L(Y).autoForm.minimum_new_negatives = e,
							min: "1",
							max: "10000",
							type: "number"
						}, null, 512), [[
							Qo,
							L(Y).autoForm.minimum_new_negatives,
							void 0,
							{ number: !0 }
						]])])]),
						U("div", Bm, [
							U("div", Vm, [
								U("button", {
									type: "button",
									class: M(["model-choice", { active: L(Y).autoForm.train_microwakeword }]),
									"aria-pressed": L(Y).autoForm.train_microwakeword,
									onClick: y[41] ||= (e) => L(Y).autoForm.train_microwakeword = !L(Y).autoForm.train_microwakeword
								}, [...y[148] ||= [
									U("i", null, "MWW", -1),
									U("span", null, [U("strong", null, "MicroWakeWord"), U("small", null, "Refresh the ESP32 and ESPHome model.")], -1),
									U("b", null, "✓", -1)
								]], 10, Hm),
								U("button", {
									type: "button",
									class: M(["model-choice", { active: L(Y).autoForm.train_openwakeword }]),
									"aria-pressed": L(Y).autoForm.train_openwakeword,
									onClick: y[42] ||= (e) => L(Y).autoForm.train_openwakeword = !L(Y).autoForm.train_openwakeword
								}, [...y[149] ||= [
									U("i", null, "OWW", -1),
									U("span", null, [U("strong", null, "openWakeWord"), U("small", null, "Refresh the openWakeWord ONNX model.")], -1),
									U("b", null, "✓", -1)
								]], 10, Um),
								U("button", {
									type: "button",
									class: M(["model-choice", { active: A.value }]),
									"aria-pressed": A.value,
									onClick: fe
								}, [...y[150] ||= [
									U("i", null, "NWW", -1),
									U("span", null, [U("strong", null, "NanoWakeWord"), U("small", null, "Refresh selected CNN and GRU models.")], -1),
									U("b", null, "✓", -1)
								]], 10, Wm)
							]),
							A.value ? (V(), H("div", Gm, [U("div", Km, [y[151] ||= U("div", null, [U("strong", null, "NanoWakeWord architectures"), U("small", null, "Select either architecture or retrain both.")], -1), U("span", null, N(L(Y).autoForm.train_nanowakeword_cnn && L(Y).autoForm.train_nanowakeword_gru ? "2 selected" : "1 selected"), 1)]), U("div", qm, [U("button", {
								type: "button",
								class: M(["architecture-choice", { active: L(Y).autoForm.train_nanowakeword_cnn }]),
								"aria-pressed": L(Y).autoForm.train_nanowakeword_cnn,
								onClick: y[43] ||= (e) => L(Y).autoForm.train_nanowakeword_cnn = !L(Y).autoForm.train_nanowakeword_cnn
							}, [...y[152] ||= [
								U("i", null, "CNN", -1),
								U("span", null, [U("strong", null, "CNN"), U("small", null, "Recommended default with stronger recall.")], -1),
								U("b", null, "✓", -1)
							]], 10, Jm), U("button", {
								type: "button",
								class: M(["architecture-choice", { active: L(Y).autoForm.train_nanowakeword_gru }]),
								"aria-pressed": L(Y).autoForm.train_nanowakeword_gru,
								onClick: y[44] ||= (e) => L(Y).autoForm.train_nanowakeword_gru = !L(Y).autoForm.train_nanowakeword_gru
							}, [...y[153] ||= [
								U("i", null, "GRU", -1),
								U("span", null, [U("strong", null, "GRU"), U("small", null, "Recurrent model tuned for fewer false triggers.")], -1),
								U("b", null, "✓", -1)
							]], 10, Ym)])])) : K("", !0),
							j.value.length ? (V(), H("section", Xm, [
								U("header", Zm, [
									y[154] ||= U("div", { class: "hard-negative-icon" }, "−", -1),
									y[155] ||= U("div", null, [
										U("span", { class: "eyebrow" }, "Optional precision tuning"),
										U("strong", null, "Hard negative training"),
										U("small", null, "Keep near-miss protection consistent whenever Auto Training refreshes a model.")
									], -1),
									U("b", null, N(o.value) + " / " + N(L(3)) + " phrases", 1)
								]),
								U("div", Qm, [y[156] ||= U("span", null, "Applied to", -1), (V(), H(B, null, z([
									"MWW",
									"OWW",
									"NWW"
								], (e) => U("i", {
									key: e,
									class: M({ active: j.value.includes(e) })
								}, N(e), 3)), 64))]),
								U("label", $m, [
									y[157] ||= U("span", null, "Phrases to reject", -1),
									R(U("textarea", {
										"onUpdate:modelValue": y[45] ||= (e) => L(Y).autoForm.generated_negative_phrases = e,
										rows: "3",
										placeholder: "One phrase per line",
										"aria-invalid": o.value > L(3)
									}, null, 8, eh), [[Qo, L(Y).autoForm.generated_negative_phrases]]),
									o.value > L(3) ? (V(), H("small", th, "Choose up to " + N(L(3)) + " phrases to reject.", 1)) : (V(), H("small", nh, "Up to " + N(L(3)) + " phrases, one per line. Saved with the schedule and synthesized for every selected model.", 1))
								]),
								L(su)(L(Y).autoForm.language) ? (V(), H("div", rh, [U("button", {
									type: "button",
									disabled: !L(Y).autoForm.wake_phrase.trim() || o.value >= L(3) || L(X)("suggest-scheduled-rejects"),
									onClick: y[46] ||= (e) => L(lu)({ scheduled: !0 })
								}, N(L(X)("suggest-scheduled-rejects") ? "Finding sound-alikes…" : "Add sound-alikes"), 9, ih)])) : K("", !0),
								y[158] ||= U("footer", null, [U("span", null, "Reviewed false wakes still receive the strongest model weight."), U("strong", null, "The actual wake phrase is ignored automatically.")], -1)
							])) : K("", !0)
						]),
						!L(Y).training.running && L(Y).training.summary?.models?.length ? (V(), H("section", ah, [U("header", null, [
							U("div", { class: M(["summary-mark", L(Y).training.summary.tone]) }, N(L(Y).training.summary.tone === "success" ? "✓" : L(Y).training.summary.tone === "error" ? "×" : "!"), 3),
							U("div", null, [
								y[159] ||= U("span", { class: "eyebrow" }, "Last completed run", -1),
								U("h4", null, N(L(Y).training.summary.wake_word), 1),
								U("p", null, [G(N(L(Y).training.summary.message), 1), L(Y).training.summary.completed_at ? (V(), H(B, { key: 0 }, [G(" · " + N(L(Cu)(L(Y).training.summary.completed_at)), 1)], 64)) : K("", !0)])
							]),
							U("span", { class: M(["pill", L(Y).training.summary.tone]) }, N(L(Y).training.summary.overall), 3)
						]), U("div", oh, [(V(!0), H(B, null, z(D.value, (e) => (V(), H("article", {
							key: `auto-${e.id}`,
							class: M(e.tone)
						}, [
							U("header", null, [U("div", null, [U("span", null, N(e.id.replaceAll("_", " ")), 1), U("strong", null, N(e.label), 1)]), U("b", null, N(e.rating), 1)]),
							U("p", null, N(e.message), 1),
							e.metrics?.length ? (V(), H("div", sh, [(V(!0), H(B, null, z(e.metrics, (e) => (V(), H("span", { key: `${e.label}-${e.value}` }, [U("small", null, N(e.label), 1), U("strong", null, N(e.value), 1)]))), 128))])) : K("", !0)
						], 2))), 128))])])) : K("", !0),
						U("div", ch, [
							U("article", null, [y[160] ||= U("span", null, "Pending negatives", -1), U("strong", null, N(Number(v.value.pending_negative_count || 0)), 1)]),
							U("article", null, [y[161] ||= U("span", null, "Next check", -1), U("strong", lh, N(v.value.next_run_at ? L(Cu)(v.value.next_run_at) : "Manual"), 1)]),
							U("article", null, [y[162] ||= U("span", null, "Last training", -1), U("strong", uh, N(v.value.last_train_finished_at ? L(Cu)(v.value.last_train_finished_at) : "Never"), 1)])
						])
					]),
					U("section", dh, [
						y[167] ||= U("header", { class: "panel-head" }, [U("div", { class: "number" }, "3"), U("div", null, [
							U("span", { class: "eyebrow" }, "Optional · Model updates"),
							U("h3", null, "Auto-training link"),
							U("p", null, "Automatically apply newly trained wake models. Satellite audio uploads do not need this link.")
						])], -1),
						U("div", fh, [U("label", ph, [
							y[164] ||= U("span", null, "Trainer public URL", -1),
							R(U("input", {
								"onUpdate:modelValue": y[47] ||= (e) => L(Y).autoForm.advertised_base_url = e,
								type: "text",
								placeholder: "Auto-detect LAN address"
							}, null, 512), [[Qo, L(Y).autoForm.advertised_base_url]]),
							U("small", null, N(L(Y).autoForm.advertised_base_url ? `Configured: ${L(Y).autoForm.advertised_base_url}` : `Detected: ${L(Y).auto.advertised_base_url || "unavailable"}`), 1)
						]), U("label", mh, [y[165] ||= U("span", null, "Tater URL", -1), R(U("input", {
							"onUpdate:modelValue": y[48] ||= (e) => L(Y).autoForm.tater_url = e,
							type: "text"
						}, null, 512), [[Qo, L(Y).autoForm.tater_url]])])]),
						U("div", hh, [
							U("span", { class: M(["pill", L(yl) ? "success" : ""]) }, N(L(yl) ? `Linked${L(Y).auto.trainer_link?.tater_name ? ` · ${L(Y).auto.trainer_link.tater_name}` : ""}` : "Not linked · optional"), 3),
							U("button", {
								type: "button",
								class: "button primary",
								disabled: L(X)("auto"),
								onClick: pe
							}, N(L(yl) ? "Relink Tater" : "Link Tater"), 9, gh),
							L(yl) ? (V(), H("button", {
								key: 0,
								type: "button",
								class: "button danger",
								disabled: L(X)("auto"),
								onClick: y[49] ||= (...e) => L(Ul) && L(Ul)(...e)
							}, "Unlink", 8, _h)) : K("", !0)
						]),
						U("div", vh, [U("label", null, [R(U("input", {
							"onUpdate:modelValue": y[50] ||= (e) => L(Y).autoForm.notify_satellites = e,
							type: "checkbox"
						}, null, 512), [[$o, L(Y).autoForm.notify_satellites]]), y[166] ||= U("span", null, [U("strong", null, "Activate after successful training"), U("small", null, "Tater applies the new word globally.")], -1)])])
					]),
					U("section", yh, [U("div", bh, [
						U("button", {
							type: "button",
							class: "button primary",
							disabled: L(X)("auto") || o.value > L(3),
							onClick: y[51] ||= (...e) => L(Bl) && L(Bl)(...e)
						}, "Save Auto Training", 8, xh),
						U("button", {
							type: "button",
							disabled: L(X)("auto"),
							onClick: y[52] ||= (e) => L(Vl)("review_now")
						}, "Review inbox now", 8, Sh),
						U("button", {
							type: "button",
							disabled: L(X)("auto") || L(Y).training.running,
							onClick: y[53] ||= (e) => L(Vl)("train_now")
						}, "Train now", 8, Ch),
						U("button", {
							type: "button",
							disabled: L(X)("auto") || !L(yl),
							onClick: y[54] ||= (e) => L(Vl)("notify_now")
						}, "Publish current word", 8, wh)
					]), U("p", Th, N(b.value), 1)])
				], 64)) : L(Y).activeView === "captured" ? (V(), H(B, { key: 8 }, [
					U("section", Eh, [y[168] ||= U("div", null, [
						U("span", { class: "eyebrow" }, "Capture review"),
						U("h2", null, "Captured Audio"),
						U("p", null, "Listen to clips from your satellites and turn every real-world event into a better model.")
					], -1), U("span", { class: M(["pill hero-pill", L(Y).captured.captured_count ? "warning" : ""]) }, N(L(Y).captured.captured_count ? `${L(Y).captured.captured_count} waiting` : "Inbox idle"), 3)]),
					U("section", Dh, [U("header", Oh, [
						y[169] ||= U("div", { class: "number" }, "1", -1),
						y[170] ||= U("div", null, [U("h3", null, "Review queue"), U("p", null, "Approve good phrases, keep false positives as negatives, or discard noise.")], -1),
						U("button", {
							type: "button",
							disabled: L(X)("captured"),
							onClick: y[55] ||= (e) => L(Al)()
						}, N(L(X)("captured") ? "Refreshing…" : "Refresh inbox"), 9, kh)
					]), U("div", Ah, [
						U("article", null, [y[171] ||= U("span", null, "Inbox", -1), U("strong", null, N(L(Y).captured.captured_count), 1)]),
						U("article", null, [y[172] ||= U("span", null, "All-word negatives", -1), U("strong", null, N(L(Y).captured.negative_count), 1)]),
						U("article", null, [y[173] ||= U("span", null, "All-word positives", -1), U("strong", null, N(L(Y).captured.personal_count), 1)])
					])]),
					U("section", jh, [y[178] ||= U("header", { class: "panel-head" }, [U("div", { class: "number" }, "2"), U("div", null, [U("h3", null, "Listen + sort"), U("p", null, "Metadata remains visible so borderline detections are easy to understand.")])], -1), L(Y).captured.items?.length ? (V(), H("div", Nh, [(V(!0), H(B, null, z(L(Y).captured.items, (e) => (V(), H("article", {
						key: e.capture_id || e.saved_as,
						class: "audio-card"
					}, [
						U("header", null, [U("div", null, [U("strong", null, N(e.original_name || e.saved_as), 1), U("small", null, N(L(Cu)(e.captured_at || e.received_at)) + " " + N(e.message || ""), 1)]), U("span", { class: M(["pill", L(Eu)(e).tone]) }, N(L(Eu)(e).label), 3)]),
						ge(e).length ? (V(), H("div", Ph, [(V(!0), H(B, null, z(ge(e), (e) => (V(), H("span", { key: e }, N(e), 1))), 128))])) : K("", !0),
						U("div", { class: M(["capture-assignment", { unassigned: !e.review_wake_word }]) }, [U("label", null, [y[175] ||= U("span", null, "Train this clip for", -1), R(U("select", { "onUpdate:modelValue": (t) => e.review_wake_word = t }, [y[174] ||= U("option", { value: "" }, "Choose a saved wake word…", -1), (V(!0), H(B, null, z(L(Y).wakeWordLibrary, (e) => (V(), H("option", {
							key: e.safe_word,
							value: e.safe_word
						}, N(e.phrase) + " · " + N(e.safe_word), 9, Ih))), 128))], 8, Fh), [[ts, e.review_wake_word]])]), U("span", { class: M(["pill", e.review_wake_word ? "success" : "warning"]) }, N(e.review_wake_word ? `Routed to ${e.review_wake_word}` : "Unassigned"), 3)], 2),
						e.transcript ? (V(), H("div", Lh, [y[176] ||= U("b", null, "STT", -1), G(" " + N(e.transcript), 1)])) : K("", !0),
						e.auto_review_guided_transcript ? (V(), H("div", Rh, [y[177] ||= U("b", null, "Guided wake check", -1), G(" " + N(e.auto_review_guided_transcript), 1)])) : K("", !0),
						U("audio", {
							controls: "",
							preload: "none",
							src: L(Du)(e, "captured")
						}, null, 8, zh),
						U("footer", null, [U("span", null, N(e.saved_as) + " · " + N(L(Tu)(e.final_format)), 1), U("div", null, [
							U("button", {
								type: "button",
								disabled: L(X)("review") || !e.review_wake_word,
								onClick: (t) => L(Pl)(e, "approve_personal")
							}, "Add positive", 8, Bh),
							U("button", {
								type: "button",
								disabled: L(X)("review") || !e.review_wake_word,
								onClick: (t) => L(Pl)(e, "mark_negative")
							}, "Mark negative", 8, Vh),
							U("button", {
								type: "button",
								class: "button danger ghost",
								disabled: L(X)("review"),
								onClick: (t) => L(Pl)(e, "discard")
							}, "Discard", 8, Hh)
						])])
					]))), 128))])) : (V(), H("div", Mh, "No captured audio yet. Clips sent by satellites will appear here."))])
				], 64)) : L(Y).activeView === "samples" || L(Y).activeView === "trainer" && L(Y).wizardStep === 1 ? (V(), H(B, { key: 9 }, [
					L(Y).activeView === "samples" ? (V(), H("section", Uh, [y[179] ||= U("div", null, [
						U("span", { class: "eyebrow" }, "Sample library"),
						U("h2", null, "Current Training Samples"),
						U("p", null, "Audit positives and negatives, trim recordings precisely, and import seed audio.")
					], -1), U("span", Wh, N(L(pl) + L(ml)) + " total", 1)])) : K("", !0),
					U("section", Gh, [
						U("header", Kh, [
							y[182] ||= U("div", { class: "number" }, "1", -1),
							y[183] ||= U("div", null, [U("h3", null, "Saved samples"), U("p", null, "Personal clips are positives. Negative clips are false wakes and hard negatives.")], -1),
							U("div", qh, [U("button", {
								type: "button",
								class: M({ active: L(Y).sampleBucket === "personal" }),
								onClick: y[56] ||= (e) => le("personal")
							}, [y[180] ||= G("Personal ", -1), U("b", null, N(L(pl)), 1)], 2), U("button", {
								type: "button",
								class: M({ active: L(Y).sampleBucket === "negative" }),
								onClick: y[57] ||= (e) => le("negative")
							}, [y[181] ||= G("Negative ", -1), U("b", null, N(L(ml)), 1)], 2)])
						]),
						U("div", Jh, [
							U("button", {
								type: "button",
								disabled: L(X)("samples"),
								onClick: y[58] ||= (e) => L(kl)()
							}, "Refresh", 8, Yh),
							U("button", {
								type: "button",
								class: "button danger ghost",
								disabled: L(X)("review") || L(pl) === 0,
								onClick: y[59] ||= (e) => L(Ll)("personal")
							}, "Clear positives", 8, Xh),
							U("button", {
								type: "button",
								class: "button danger ghost",
								disabled: L(X)("review") || L(ml) === 0,
								onClick: y[60] ||= (e) => L(Ll)("negative")
							}, "Clear negatives", 8, Zh)
						]),
						L(vl).length ? (V(), H("div", $h, [(V(!0), H(B, null, z(g.value, (e) => (V(), H("article", {
							key: e.saved_as,
							class: "audio-card"
						}, [
							U("header", null, [U("div", null, [U("strong", null, N(e.saved_as), 1), U("small", null, N(_e(e)), 1)]), U("div", eg, [e.trimmed ? (V(), H("span", tg, "Trimmed")) : K("", !0), U("span", { class: M(["pill", L(Y).sampleBucket === "personal" ? "success" : "error"]) }, N(L(Y).sampleBucket === "personal" ? "Positive" : "Negative"), 3)])]),
							e.transcript ? (V(), H("div", ng, [y[184] ||= U("b", null, "STT", -1), G(" " + N(e.transcript), 1)])) : K("", !0),
							e.auto_review_guided_transcript ? (V(), H("div", rg, [y[185] ||= U("b", null, "Guided wake check", -1), G(" " + N(e.auto_review_guided_transcript), 1)])) : K("", !0),
							U("audio", {
								controls: "",
								preload: "none",
								src: L(Du)(e, L(Y).sampleBucket)
							}, null, 8, ig),
							U("footer", null, [U("span", null, N(L(Tu)(e.final_format)), 1), U("div", null, [
								U("button", {
									type: "button",
									onClick: (t) => ue(e, L(Y).sampleBucket)
								}, "Trim", 8, ag),
								e.trimmed ? (V(), H("button", {
									key: 0,
									type: "button",
									onClick: (t) => L(Il)(e, L(Y).sampleBucket)
								}, "Revert", 8, og)) : K("", !0),
								U("button", {
									type: "button",
									class: "button danger ghost",
									disabled: L(X)("review"),
									onClick: (t) => L(Fl)(e, L(Y).sampleBucket)
								}, "Remove", 8, sg)
							])])
						]))), 128))])) : (V(), H("div", Qh, "No " + N(L(Y).sampleBucket) + " samples saved yet.", 1)),
						_.value > 1 ? (V(), H("div", cg, [
							U("button", {
								type: "button",
								disabled: L(Y).samplePage[L(Y).sampleBucket] === 0,
								onClick: y[61] ||= (e) => L(Y).samplePage[L(Y).sampleBucket]--
							}, "Previous", 8, lg),
							U("span", null, "Page " + N(L(Y).samplePage[L(Y).sampleBucket] + 1) + " of " + N(_.value), 1),
							U("button", {
								type: "button",
								disabled: L(Y).samplePage[L(Y).sampleBucket] >= _.value - 1,
								onClick: y[62] ||= (e) => L(Y).samplePage[L(Y).sampleBucket]++
							}, "Next", 8, ug)
						])) : K("", !0)
					]),
					U("section", dg, [
						y[187] ||= U("header", { class: "panel-head" }, [U("div", { class: "number" }, "2"), U("div", null, [U("h3", null, "Manual sample import"), U("p", null, "Optional seed recordings are normalized to the trainer’s required WAV format.")])], -1),
						U("label", fg, [
							U("input", {
								ref_key: "uploadInput",
								ref: t,
								type: "file",
								multiple: "",
								accept: "audio/*,.wav,.mp3,.m4a,.flac,.ogg,.aac,.webm,.opus",
								onChange: y[63] ||= (...e) => L(jl) && L(jl)(...e)
							}, null, 544),
							y[186] ||= U("span", null, [U("strong", null, "Choose one or many audio files"), U("small", null, "WAV, MP3, M4A, FLAC, OGG, AAC, OPUS, and WEBM")], -1),
							U("b", null, N(L(Y).selectedFiles.length ? `${L(Y).selectedFiles.length} selected` : "Browse"), 1)
						]),
						U("button", {
							type: "button",
							class: "button primary",
							disabled: !L(Y).session.safe_word || !L(Y).selectedFiles.length || L(X)("upload"),
							onClick: y[64] ||= (e) => L(Nl)(t.value)
						}, N(L(X)("upload") ? "Uploading…" : "Upload selected samples"), 9, pg),
						U("div", mg, [
							U("div", null, [U("strong", null, N(L(Y).uploadLabel), 1), U("span", null, N(L(Y).uploadProgress) + "%", 1)]),
							U("div", hg, [U("i", { style: ce({ width: `${L(Y).uploadProgress}%` }) }, null, 4)]),
							U("small", null, N(L(Y).uploadDetail), 1)
						])
					]),
					L(Y).activeView === "trainer" ? (V(), H("div", gg, [U("button", {
						type: "button",
						onClick: y[65] ||= (e) => L(Y).wizardStep = 0
					}, "Back to phrase"), U("button", {
						type: "button",
						class: "primary",
						onClick: y[66] ||= (e) => L(Y).wizardStep = 2
					}, [y[188] ||= G("Continue to models", -1), W(J, { name: "next" })])])) : K("", !0)
				], 64)) : L(Y).activeView === "data" ? (V(), H(B, { key: 10 }, [
					U("section", _g, [y[189] ||= U("div", null, [
						U("span", { class: "eyebrow" }, "Local storage"),
						U("h2", null, "Data Management"),
						U("p", null, "See exactly what the trainer has downloaded, generated, recorded, and produced.")
					], -1), U("span", vg, N(L(wu)(L(Y).managedData.total_size_bytes)) + " total", 1)]),
					K("", !0),
					U("section", yg, [
						U("header", bg, [
							y[194] ||= U("div", { class: "number" }, "i", -1),
							y[195] ||= U("div", null, [U("h3", null, "Trainer storage"), U("p", null, "Deleting an item is permanent. Required downloads and generated caches will be rebuilt the next time training needs them.")], -1),
							U("button", {
								type: "button",
								disabled: L(X)("data") || L(X)("data-delete"),
								onClick: y[68] ||= (e) => L(Xl)()
							}, N(L(X)("data") ? "Scanning…" : "Refresh sizes"), 9, xg)
						]),
						U("div", Sg, [
							U("article", null, [y[196] ||= U("span", null, "Space used", -1), U("strong", Cg, N(L(wu)(L(Y).managedData.total_size_bytes)), 1)]),
							U("article", null, [y[197] ||= U("span", null, "Files", -1), U("strong", null, N(Number(L(Y).managedData.total_file_count || 0).toLocaleString()), 1)]),
							U("article", null, [y[198] ||= U("span", null, "Individual items", -1), U("strong", null, N(L(Y).managedData.items.length), 1)])
						]),
						L(Y).training.running ? (V(), H("p", wg, "Stop the active training session before deleting data.")) : K("", !0)
					]),
					(V(!0), H(B, null, z(ne.value, (e, t) => (V(), H("section", {
						key: e.name,
						class: "panel data-panel"
					}, [U("header", Tg, [U("div", Eg, N(t + 1), 1), U("div", null, [U("h3", null, N(e.name), 1), U("p", null, N(e.items.length) + " separately managed item" + N(e.items.length === 1 ? "" : "s"), 1)])]), U("div", Dg, [(V(!0), H(B, null, z(e.items, (e) => (V(), H("article", {
						key: e.id,
						class: M(["data-row", { empty: !e.file_count }])
					}, [
						U("div", Og, [
							U("div", kg, [U("strong", null, N(e.label), 1), U("code", null, N(e.location), 1)]),
							U("small", null, N(e.description), 1),
							e.rebuild_note ? (V(), H("span", Ag, N(e.rebuild_note), 1)) : K("", !0)
						]),
						U("div", jg, [U("strong", null, N(L(wu)(e.size_bytes)), 1), U("span", null, N(Number(e.file_count || 0).toLocaleString()) + " file" + N(e.file_count === 1 ? "" : "s"), 1)]),
						U("button", {
							type: "button",
							class: "button danger ghost",
							disabled: !e.file_count || L(Y).training.running || L(X)("data") || L(X)("data-delete"),
							onClick: (t) => L(Zl)(e)
						}, N(L(X)("data-delete") ? "Please wait…" : "Delete"), 9, Mg)
					], 2))), 128))])]))), 128)),
					!L(X)("data") && !L(Y).managedData.items.length ? (V(), H("section", Ng, "No managed trainer data was found.")) : K("", !0)
				], 64)) : K("", !0)
			], 64)) : (V(), H("div", qf, [...y[79] ||= [U("span", { class: "spinner" }, null, -1), U("strong", null, "Connecting to the trainer…", -1)]]))]),
			L(Y).initialized ? (V(), H("footer", Pg, [U("span", Fg, [
				W(J, { name: "link" }),
				G(N(L(yl) ? "Tater linked" : "Local trainer"), 1),
				U("button", {
					type: "button",
					class: "text-button",
					onClick: pe
				}, N(L(yl) ? "Connection" : "Link Tater"), 1)
			]), y[199] ||= U("span", null, "Recordings, results, and every saved version stay with the word.", -1)])) : K("", !0),
			U("dialog", {
				ref_key: "trainingLogDialog",
				ref: r,
				class: "modal training-log-dialog",
				"aria-labelledby": "training-log-title",
				onClose: y[70] ||= (e) => L(Y).consoleOpen = !1
			}, [U("header", Ig, [y[200] ||= U("div", null, [U("h2", { id: "training-log-title" }, "Training log"), U("p", null, "Training continues while this window is closed.")], -1), U("div", Lg, [c.value ? K("", !0) : (V(), H("button", {
				key: 0,
				type: "button",
				class: "console-follow",
				onClick: oe
			}, "Jump to latest")), U("button", {
				type: "button",
				autofocus: "",
				onClick: y[69] ||= (e) => r.value?.close()
			}, "Close")])]), U("pre", {
				ref_key: "consoleLog",
				ref: n,
				class: "console-log",
				tabindex: "0",
				"aria-label": "Live training output",
				onScrollPassive: ae
			}, [(V(!0), H(B, null, z(C.value, (e, t) => (V(), H("span", {
				key: `${t}-${e}`,
				class: M(ve(e))
			}, N(e), 3))), 128))], 544)], 544),
			(V(), aa(Jn, { to: "body" }, [L(Y).taterLinkOpen ? (V(), H("div", {
				key: 0,
				class: "modal-backdrop",
				onClick: y[74] ||= ss((e) => L(Y).taterLinkOpen = !1, ["self"])
			}, [U("section", Rg, [
				U("header", zg, [U("div", null, [
					y[201] ||= U("span", { class: "eyebrow" }, "Optional · Auto-training link", -1),
					U("h2", null, N(d.value ? "Tater linked" : "Link Tater"), 1),
					U("p", null, N(d.value ? "This trainer can securely publish wake-word updates." : "Enter the short-lived code shown in Tater Voice Settings."), 1)
				]), U("button", {
					type: "button",
					onClick: y[71] ||= (e) => L(Y).taterLinkOpen = !1
				}, "Close")]),
				y[207] ||= U("p", { class: "workspace-note" }, "For model updates only. To send audio, set this trainer’s URL in Tater or the HA bridge. No link required.", -1),
				d.value ? (V(), H("div", Bg, [
					y[202] ||= U("i", null, "✓", -1),
					U("strong", null, "Successfully linked" + N(L(Y).auto.trainer_link?.tater_name ? ` to ${L(Y).auto.trainer_link.tater_name}` : ""), 1),
					y[203] ||= U("span", null, "The private link key is stored locally and is never displayed.", -1)
				])) : (V(), H("div", Vg, [
					U("label", Hg, [y[204] ||= U("span", null, "Tater address", -1), R(U("input", {
						"onUpdate:modelValue": y[72] ||= (e) => l.value = e,
						type: "text"
					}, null, 512), [[Qo, l.value]])]),
					U("label", Ug, [y[205] ||= U("span", null, "Tater pairing code", -1), R(U("input", {
						id: "pairing-code",
						"onUpdate:modelValue": y[73] ||= (e) => u.value = e,
						class: "pairing-code",
						maxlength: "9",
						placeholder: "ABCD-EFGH",
						autocomplete: "off",
						onInput: me
					}, null, 544), [[Qo, u.value]])]),
					y[206] ||= U("small", null, "In Tater or the HA bridge, open the Auto-training link section.", -1),
					U("button", {
						type: "button",
						class: "button primary",
						disabled: L(X)("link"),
						onClick: he
					}, N(L(X)("link") ? "Linking securely…" : "Link Tater"), 9, Wg)
				]))
			])])) : K("", !0)])),
			W(zu),
			W(to, { name: "toast" }, {
				default: Dn(() => [L(Y).toast.message ? (V(), H("div", {
					key: 0,
					class: M(["toast", L(Y).toast.tone]),
					role: "status"
				}, N(L(Y).toast.message), 3)) : K("", !0)]),
				_: 1
			})
		]));
	}
}), Yg = document.getElementById("trainer-app");
if (!Yg) throw Error("Missing #trainer-app mount point");
ps(Jg).mount(Yg);
//#endregion

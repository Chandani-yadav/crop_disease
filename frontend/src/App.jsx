import { useMemo, useState, useEffect } from 'react';
import { Sprout, ScanSearch, UploadCloud, Leaf, ShieldCheck, Activity, ArrowRight, Image as ImageIcon, RotateCcw, Info, CheckCircle2, AlertTriangle, Menu, Cpu, AlertCircle, User, LogIn, LogOut, UserPlus, Lock, Mail, Eye, EyeOff, X } from 'lucide-react';
import { getCurrentUser, loginUser, logoutUser, registerUser } from './auth';

const API_BASE = 'http://127.0.0.1:8000';
const API_URL = `${API_BASE}/predict`;

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [mode, setMode] = useState('api'); // Default to FastAPI ML model backend
  const [backendHealth, setBackendHealth] = useState(null);

  // Local auth state
  const [currentUser, setCurrentUser] = useState(() => getCurrentUser());
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authTab, setAuthTab] = useState('login');
  const [authForm, setAuthForm] = useState({ name: '', email: '', password: '', confirmPassword: '' });
  const [authError, setAuthError] = useState('');
  const [authLoading, setAuthLoading] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const formattedSize = useMemo(() => file ? `${(file.size / 1024 / 1024).toFixed(2)} MB` : '', [file]);

  // Check backend status on mount and poll occasionally
  useEffect(() => {
    async function checkBackend() {
      try {
        const res = await fetch(`${API_BASE}/`);
        if (res.ok) {
          const data = await res.json();
          setBackendHealth(data);
        } else {
          setBackendHealth({ status: 'error' });
        }
      } catch {
        setBackendHealth({ status: 'offline' });
      }
    }
    checkBackend();
    const interval = setInterval(checkBackend, 15000);
    return () => clearInterval(interval);
  }, []);

  function chooseFile(nextFile) {
    setError('');
    setResult(null);
    if (!nextFile) return;
    if (!nextFile.type.startsWith('image/')) {
      setError('Please select a JPG, PNG, or other supported image file.');
      return;
    }
    if (nextFile.size > 10 * 1024 * 1024) {
      setError('Please choose an image smaller than 10 MB.');
      return;
    }
    setFile(nextFile);
    setPreview(URL.createObjectURL(nextFile));
  }

  async function analyze() {
    if (!currentUser) {
      openAuthModal('login');
      setAuthError('Please sign in or register to analyze leaf images.');
      return;
    }
    if (!file) {
      setError('Upload a clear photo of a single plant leaf first.');
      return;
    }
    setLoading(true);
    setError('');
    setResult(null);

    if (mode === 'api') {
      try {
        const body = new FormData();
        body.append('file', file);
        const response = await fetch(API_URL, { method: 'POST', body });
        if (!response.ok) throw new Error(`API returned HTTP ${response.status}`);
        const data = await response.json();
        setResult(data);
      } catch (e) {
        setError(`Could not connect to FastAPI at ${API_URL}. Please start the backend server: 'uvicorn main:app --reload --port 8000' or switch to Demo mode. (${e.message})`);
      } finally {
        setLoading(false);
      }
      return;
    }

    // UI Demo Mode
    window.setTimeout(() => {
      setResult({
        crop: 'Tomato (example)',
        disease: 'Early blight (sample result)',
        confidence: 0.92,
        status: 'demo',
        is_healthy: false,
        advice: [
          'Inspect several leaves and check whether symptoms are spreading.',
          'Avoid wetting foliage while watering; improve airflow around plants.',
          'Confirm the diagnosis with a local agricultural expert before treatment.'
        ],
        note: 'Illustrative demo output only — switch to FastAPI Backend to run live model.'
      });
      setLoading(false);
    }, 800);
  }

  function reset() {
    setFile(null);
    setPreview('');
    setResult(null);
    setError('');
  }

  function openAuthModal(tab = 'login') {
    setAuthTab(tab);
    setAuthError('');
    setShowPassword(false);
    setAuthForm({ name: '', email: '', password: '', confirmPassword: '' });
    setAuthModalOpen(true);
    setMobileMenuOpen(false);
  }

  async function handleAuthSubmit(e) {
    e.preventDefault();
    setAuthError('');
    setAuthLoading(true);
    try {
      const user = authTab === 'register'
        ? await registerUser(authForm)
        : await loginUser(authForm);
      setCurrentUser(user);
      setAuthModalOpen(false);
      setAuthForm({ name: '', email: '', password: '', confirmPassword: '' });
    } catch (err) {
      setAuthError(err.message || 'Authentication failed.');
    } finally {
      setAuthLoading(false);
    }
  }

  function handleLogout() {
    logoutUser();
    setCurrentUser(null);
    setMobileMenuOpen(false);
  }

  useEffect(() => {
    if (!authModalOpen) return;
    function onKeyDown(e) {
      if (e.key === 'Escape') setAuthModalOpen(false);
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [authModalOpen]);

  const backendStatusText = useMemo(() => {
    if (!backendHealth) return { label: 'Checking backend...', cls: 'offline' };
    if (backendHealth.status === 'offline') return { label: 'Backend offline (run uvicorn)', cls: 'offline' };
    if (backendHealth.model_status === 'loaded') return { label: `Backend connected • EfficientNet-B0 active (${backendHealth.device?.toUpperCase()})`, cls: 'online' };
    return { label: 'Backend online • Awaiting training checkpoint', cls: 'waiting' };
  }, [backendHealth]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#home">
          <span className="brand-icon"><Sprout size={23}/></span>
          <span>CropCare<span className="brand-ai"> AI</span></span>
        </a>
        <nav>
          <a href="#how">How it works</a>
          <a href="#about">About project</a>
          <a className="nav-cta" href="#scanner">Try scanner <ArrowRight size={15}/></a>
          {currentUser ? (
            <div className="user-controls">
              <span className="user-pill" title={currentUser.email}>
                <User size={14}/> {currentUser.name}
              </span>
              <button type="button" className="auth-btn ghost" onClick={handleLogout}>
                <LogOut size={14}/> Logout
              </button>
            </div>
          ) : (
            <div className="user-controls">
              <button type="button" className="auth-btn ghost" onClick={() => openAuthModal('login')}>
                <LogIn size={14}/> Login
              </button>
              <button type="button" className="auth-btn outline" onClick={() => openAuthModal('register')}>
                <UserPlus size={14}/> Register
              </button>
            </div>
          )}
        </nav>
        <button type="button" className="mobile-menu" aria-label="Menu" onClick={() => setMobileMenuOpen((v) => !v)}>
          {mobileMenuOpen ? <X/> : <Menu/>}
        </button>
      </header>

      {mobileMenuOpen && (
        <div className="mobile-drawer">
          <a href="#how" onClick={() => setMobileMenuOpen(false)}>How it works</a>
          <a href="#about" onClick={() => setMobileMenuOpen(false)}>About project</a>
          <a href="#scanner" onClick={() => setMobileMenuOpen(false)}>Try scanner</a>
          {currentUser ? (
            <div className="mobile-auth-row">
              <span className="user-pill"><User size={14}/> {currentUser.name}</span>
              <button type="button" className="auth-btn ghost" onClick={handleLogout}><LogOut size={14}/> Logout</button>
            </div>
          ) : (
            <div className="mobile-auth-row">
              <button type="button" className="auth-btn ghost" onClick={() => openAuthModal('login')}><LogIn size={14}/> Login</button>
              <button type="button" className="auth-btn outline" onClick={() => openAuthModal('register')}><UserPlus size={14}/> Register</button>
            </div>
          )}
        </div>
      )}

      <main id="home">
        <section className="hero">
          <div className="hero-copy">
            <div className="eyebrow"><span className="pulse-dot"></span> AI-ASSISTED PLANT HEALTH</div>
            <h1>Healthier crops<br/>start with <em>one leaf.</em></h1>
            <p className="hero-lede">A deep-learning crop disease detection system that uses computer vision (EfficientNet-B0) to identify plant leaf symptoms and provide immediate management guidance.</p>
            <div className="hero-actions">
              <a className="button primary" href="#scanner">Analyze a leaf <ArrowRight size={17}/></a>
              <a className="text-link" href="#how">Explore the process <ArrowRight size={15}/></a>
            </div>
            <div className="trust-row">
              <span><ShieldCheck size={17}/> 38 Plant Disease Categories</span>
              <span><Activity size={17}/> PyTorch EfficientNet-B0</span>
            </div>
          </div>
          <div className="hero-visual">
            <div className="image-glow"></div>
            <img className="hero-leaf" src="https://images.unsplash.com/photo-1518531933037-91b2f5f229cc?auto=format&fit=crop&w=1000&q=85" alt="Close-up of a green leaf" />
            <div className="floating-card card-top">
              <span className="mini-icon"><ScanSearch size={18}/></span>
              <span><b>Leaf analysis</b><small>Image classification workflow</small></span>
              <span className="status-dot"></span>
            </div>
            <div className="floating-card card-bottom">
              <div className="health-ring"><Leaf size={18}/></div>
              <span><b>Plant health, in focus</b><small>Upload · Analyze · Learn</small></span>
            </div>
            <div className="decor-circle"></div>
          </div>
        </section>

        <section className="stats-strip">
          <div><span className="stat-icon"><ScanSearch size={20}/></span><span><b>Image-first</b><small>Leaf photo input</small></span></div>
          <div><span className="stat-icon"><Activity size={20}/></span><span><b>Transfer learning</b><small>EfficientNet-B0 pipeline</small></span></div>
          <div><span className="stat-icon"><ShieldCheck size={20}/></span><span><b>Decision support</b><small>Responsible guidance</small></span></div>
        </section>

        <section className="scanner-section" id="scanner">
          <div className="section-heading">
            <div className="eyebrow">THE LEAF SCANNER</div>
            <h2>Let’s look closer.</h2>
            <p>Upload a clear leaf image to diagnose plant conditions with deep learning.</p>
          </div>
          <div className="scanner-layout">
            <div className="upload-panel">
              <div className="panel-top">
                <span className="step-number">01</span>
                <div>
                  <h3>Upload leaf image</h3>
                  <p>Use a sharp, well-lit photo with one leaf in focus.</p>
                </div>
              </div>

              <div className={`backend-indicator ${backendStatusText.cls}`}>
                <Cpu size={13} /> {backendStatusText.label}
              </div>

              {!currentUser && (
                <div className="auth-banner">
                  <div className="auth-banner-copy">
                    <Lock size={15}/>
                    <span>Sign in or register locally to analyze leaf images.</span>
                  </div>
                  <div className="auth-banner-actions">
                    <button type="button" className="auth-btn ghost" onClick={() => openAuthModal('login')}>Login</button>
                    <button type="button" className="auth-btn outline" onClick={() => openAuthModal('register')}>Register</button>
                  </div>
                </div>
              )}

              <label className={`dropzone ${preview ? 'has-preview' : ''}`} onDragOver={e => e.preventDefault()} onDrop={e => {e.preventDefault(); chooseFile(e.dataTransfer.files?.[0]);}}>
                {preview ? <img src={preview} alt="Selected leaf preview"/> : (
                  <div className="upload-placeholder">
                    <span className="upload-symbol"><UploadCloud size={28}/></span>
                    <b>Drop your image here</b>
                    <span>or <u>browse files</u></span>
                    <small>JPG, PNG · Max 10 MB</small>
                  </div>
                )}
                <input type="file" accept="image/*" onChange={e => chooseFile(e.target.files?.[0])}/>
              </label>

              {file && (
                <div className="file-row">
                  <ImageIcon size={17}/>
                  <span><b>{file.name}</b><small>{formattedSize}</small></span>
                  <button className="icon-button" onClick={reset} aria-label="Remove image"><RotateCcw size={16}/></button>
                </div>
              )}

              <div className="mode-row">
                <label htmlFor="mode">Analysis mode</label>
                <select id="mode" value={mode} onChange={e => {setMode(e.target.value); setResult(null);}}>
                  <option value="api">FastAPI ML Backend (Live)</option>
                  <option value="demo">UI Demo (Sample output)</option>
                </select>
              </div>

              {mode === 'demo' && (
                <p className="mode-note"><Info size={14}/> Demo mode displays sample data; it does not analyze your photo.</p>
              )}

              <button className="button primary analyze-button" onClick={analyze} disabled={loading}>
                {loading ? <><span className="spinner"></span> Analyzing leaf with AI…</> : <>Analyze image <ArrowRight size={17}/></>}
              </button>

              {error && <p className="error-message"><AlertTriangle size={16}/>{error}</p>}
            </div>

            <div className="result-panel">
              <div className="panel-top">
                <span className="step-number">02</span>
                <div>
                  <h3>Analysis result</h3>
                  <p>Deep learning classification and care recommendations.</p>
                </div>
              </div>

              {!result ? (
                <div className="empty-result">
                  <div className="empty-art">
                    <div className="art-ring ring-one"></div>
                    <div className="art-ring ring-two"></div>
                    <div className="leaf-placeholder"><Sprout size={48}/></div>
                    <span className="spark spark-a">✳</span>
                    <span className="spark spark-b">✦</span>
                  </div>
                  <b>Waiting for an image</b>
                  <p>Your result panel is ready. Upload a leaf photo to run inference.</p>
                  <div className="result-skeleton"><span></span><span></span><span></span></div>
                </div>
              ) : (
                <div className="result-content">
                  <div className={`result-badge ${
                    result.status === 'model' ? (result.is_healthy ? 'badge-healthy' : 'badge-model') :
                    result.status === 'pending_training' ? 'badge-pending' : 'demo-badge'
                  }`}>
                    {result.status === 'model' ? <CheckCircle2 size={15}/> : result.status === 'pending_training' ? <AlertCircle size={15}/> : <Info size={15}/>}
                    {result.status === 'model' ? (result.is_healthy ? 'Healthy Leaf Confirmed' : 'Model Inference Complete') :
                     result.status === 'pending_training' ? 'Awaiting Model Training' : 'Sample Demonstration'}
                  </div>

                  <div className="result-title">
                    <span className="result-leaf"><Leaf size={24}/></span>
                    <div>
                      <small>Identified Crop & Diagnosis</small>
                      <h4>{result.disease || 'Prediction returned'}</h4>
                      <p>{result.crop || 'Crop not specified'}</p>
                    </div>
                  </div>

                  {result.confidence > 0 && (
                    <div className="confidence-box">
                      <div className="confidence-label">
                        <span>Model confidence</span>
                        <b>{Math.round(result.confidence * 100)}%</b>
                      </div>
                      <div className="progress-track">
                        <span style={{width:`${Math.round(result.confidence * 100)}%`}}></span>
                      </div>
                      <small>Confidence reflects probability distribution over 38 trained classes.</small>
                    </div>
                  )}

                  {result.top_alternatives?.length > 0 && (
                    <div className="alt-box">
                      <h6>Secondary Candidates</h6>
                      {result.top_alternatives.map((alt, i) => (
                        <div key={i} className="alt-item">
                          <span>{alt.label}</span>
                          <b>{alt.confidence}%</b>
                        </div>
                      ))}
                    </div>
                  )}

                  {result.advice?.length > 0 && (
                    <div className="advice">
                      <h5>Recommended Actions & Guidance</h5>
                      {result.advice.map((item, i) => (
                        <p key={i}><CheckCircle2 size={15}/>{item}</p>
                      ))}
                    </div>
                  )}

                  {result.note && (
                    <p className="result-note"><Info size={15}/>{result.note}</p>
                  )}

                  <button className="button secondary full-width" onClick={reset}>
                    Analyze another image <RotateCcw size={15}/>
                  </button>
                </div>
              )}
            </div>
          </div>
          <p className="disclaimer">
            <Info size={15}/> Educational and decision-support prototype. Always confirm suspected plant diseases with a qualified agronomist or extension officer before applying chemical treatments.
          </p>
        </section>

        <section className="how-section" id="how">
          <div className="section-heading">
            <div className="eyebrow">SIMPLE BY DESIGN</div>
            <h2>From leaf photo to insight.</h2>
            <p>The complete end-to-end pipeline connecting the React client to our PyTorch model.</p>
          </div>
          <div className="process-grid">
            <article className="process-card"><span className="process-index">01 / INPUT</span><div className="process-icon"><UploadCloud size={24}/></div><h3>Capture</h3><p>Upload a clear photo of a crop leaf from a phone or computer.</p></article>
            <article className="process-card"><span className="process-index">02 / PROCESS</span><div className="process-icon"><ScanSearch size={24}/></div><h3>Pre-process</h3><p>Resize to 256, center-crop to 224, and normalize with ImageNet mean and std.</p></article>
            <article className="process-card"><span className="process-index">03 / PREDICT</span><div className="process-icon"><Activity size={24}/></div><h3>Classify</h3><p>EfficientNet-B0 convolutional network extracts deep features to predict disease.</p></article>
            <article className="process-card"><span className="process-index">04 / INFORM</span><div className="process-icon"><Leaf size={24}/></div><h3>Action Plan</h3><p>Show confidence scores, secondary candidates, and tailored agronomic guidance.</p></article>
          </div>
        </section>

        <section className="about-section" id="about">
          <div className="about-visual">
            <img src="https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=1000&q=85" alt="Green agricultural field"/>
          </div>
          <div className="about-copy">
            <div className="eyebrow">ABOUT THE PROJECT</div>
            <h2>Technology that supports better crop care.</h2>
            <p>CropCare AI applies deep transfer learning to recognize subtle visual patterns in plant leaves across 14 crop species and 26 distinct plant diseases, providing fast first-pass screening and actionable agronomic advice.</p>
            <ul>
              <li><CheckCircle2 size={17}/> React + Vite responsive interface with live preview</li>
              <li><CheckCircle2 size={17}/> FastAPI prediction endpoint with PyTorch inference</li>
              <li><CheckCircle2 size={17}/> EfficientNet-B0 architecture with transfer learning</li>
              <li><CheckCircle2 size={17}/> Actionable management steps for every disease class</li>
            </ul>
            <a className="text-link" href="#scanner">Try the interface <ArrowRight size={15}/></a>
          </div>
        </section>
      </main>

      <footer>
        <a className="brand footer-brand" href="#home">
          <span className="brand-icon"><Sprout size={20}/></span>
          <span>CropCare<span className="brand-ai"> AI</span></span>
        </a>
        <p>CropCare AI Project • EfficientNet-B0 + FastAPI + React</p>
        <span className="footer-note">Not a substitute for certified agronomist diagnosis.</span>
      </footer>

      {authModalOpen && (
        <div className="auth-overlay" role="dialog" aria-modal="true" aria-labelledby="auth-modal-title" onClick={(e) => { if (e.target === e.currentTarget) setAuthModalOpen(false); }}>
          <div className="auth-modal">
            <button type="button" className="auth-close" aria-label="Close" onClick={() => setAuthModalOpen(false)}>
              <X size={18}/>
            </button>

            <div className="auth-header">
              <span className="brand-icon"><Sprout size={20}/></span>
              <div>
                <h3 id="auth-modal-title">{authTab === 'login' ? 'Welcome back' : 'Create an account'}</h3>
                <p>{authTab === 'login' ? 'Sign in with your locally saved credentials.' : 'Register to save your credentials locally on this device.'}</p>
              </div>
            </div>

            <div className="auth-tabs" role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={authTab === 'login'}
                className={authTab === 'login' ? 'active' : ''}
                onClick={() => { setAuthTab('login'); setAuthError(''); }}
              >
                <LogIn size={14}/> Login
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={authTab === 'register'}
                className={authTab === 'register' ? 'active' : ''}
                onClick={() => { setAuthTab('register'); setAuthError(''); }}
              >
                <UserPlus size={14}/> Register
              </button>
            </div>

            <form className="auth-form" onSubmit={handleAuthSubmit}>
              {authTab === 'register' && (
                <label className="auth-field">
                  <span>Full name</span>
                  <div className="input-wrap">
                    <User size={15}/>
                    <input
                      type="text"
                      placeholder="e.g. Alex Patel"
                      value={authForm.name}
                      onChange={(e) => setAuthForm({ ...authForm, name: e.target.value })}
                      required
                    />
                  </div>
                </label>
              )}

              <label className="auth-field">
                <span>Email address</span>
                <div className="input-wrap">
                  <Mail size={15}/>
                  <input
                    type="email"
                    placeholder="you@example.com"
                    value={authForm.email}
                    onChange={(e) => setAuthForm({ ...authForm, email: e.target.value })}
                    required
                  />
                </div>
              </label>

              <label className="auth-field">
                <span>Password</span>
                <div className="input-wrap">
                  <Lock size={15}/>
                  <input
                    type={showPassword ? 'text' : 'password'}
                    placeholder="Minimum 6 characters"
                    value={authForm.password}
                    onChange={(e) => setAuthForm({ ...authForm, password: e.target.value })}
                    required
                  />
                  <button type="button" className="pw-toggle" aria-label={showPassword ? 'Hide password' : 'Show password'} onClick={() => setShowPassword((v) => !v)}>
                    {showPassword ? <EyeOff size={15}/> : <Eye size={15}/>}
                  </button>
                </div>
              </label>

              {authTab === 'register' && (
                <label className="auth-field">
                  <span>Confirm password</span>
                  <div className="input-wrap">
                    <Lock size={15}/>
                    <input
                      type={showPassword ? 'text' : 'password'}
                      placeholder="Re-enter your password"
                      value={authForm.confirmPassword}
                      onChange={(e) => setAuthForm({ ...authForm, confirmPassword: e.target.value })}
                      required
                    />
                  </div>
                </label>
              )}

              {authError && <p className="error-message"><AlertTriangle size={15}/>{authError}</p>}

              <button type="submit" className="button primary full-width" disabled={authLoading}>
                {authLoading ? 'Please wait…' : authTab === 'login' ? 'Sign in' : 'Create local account'}
                <ArrowRight size={16}/>
              </button>
            </form>

            <p className="auth-storage-note">
              <Info size={13}/> Credentials are stored locally in your browser via <code>localStorage</code>.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

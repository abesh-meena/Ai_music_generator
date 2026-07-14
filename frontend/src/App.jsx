import { useState, useRef, useCallback, useEffect } from 'react'
import './App.css'

const API_BASE = 'http://localhost:8000'

const GENRES = [
  { id: 'auto', label: 'Auto', icon: '✨' },
  { id: 'pop', label: 'Pop', icon: '🎵' },
  { id: 'lofi', label: 'Lo-Fi', icon: '🌙' },
  { id: 'rock', label: 'Rock', icon: '🎸' },
  { id: 'jazz', label: 'Jazz', icon: '🎷' },
  { id: 'classical', label: 'Classical', icon: '🎻' },
  { id: 'edm', label: 'EDM', icon: '🎧' },
  { id: 'rnb', label: 'R&B', icon: '💜' },
  { id: 'hiphop', label: 'Hip-Hop', icon: '🎤' },
]

const STEPS = [
  { key: 'lyrics', icon: '✍️', label: 'Lyrics' },
  { key: 'vocals', icon: '🎤', label: 'Vocals' },
  { key: 'instrumental', icon: '🎸', label: 'Beat' },
  { key: 'mixing', icon: '🎛️', label: 'Mix' },
]

const STEP_ORDER = ['lyrics', 'vocals', 'instrumental', 'mixing', 'completed']

function StepTracker({ currentStep }) {
  const currentIndex = STEP_ORDER.indexOf(currentStep)

  return (
    <div className="step-tracker">
      {STEPS.map((step, i) => {
        const stepIndex = STEP_ORDER.indexOf(step.key)
        let state = 'pending'
        if (currentIndex > stepIndex) state = 'completed'
        else if (currentIndex === stepIndex) state = 'active'

        return (
          <div key={step.key} style={{ display: 'flex', alignItems: 'center' }}>
            <div className={`step-item ${state}`}>
              <div className="step-circle">
                {state === 'completed' ? '✓' : step.icon}
              </div>
              <span className="step-label">{step.label}</span>
            </div>
            {i < STEPS.length - 1 && (
              <div className={`step-connector ${currentIndex > stepIndex ? 'completed' : ''}`} />
            )}
          </div>
        )
      })}
    </div>
  )
}

function GenreSelector({ genre, setGenre, disabled }) {
  return (
    <div className="genre-section">
      <label>Genre</label>
      <div className="genre-chips">
        {GENRES.map((g) => (
          <button
            key={g.id}
            type="button"
            className={`genre-chip ${genre === g.id ? 'active' : ''}`}
            onClick={() => setGenre(g.id)}
            disabled={disabled}
          >
            {g.icon} {g.label}
          </button>
        ))}
      </div>
    </div>
  )
}

function ResultPlayer({ task }) {
  if (!task) return null;

  return (
    <div className="result-player">
      <div className="result-header">
        <span className="result-icon">🎧</span>
        <div className="result-title">
          <h3>Generation Complete</h3>
          <p>Your multi-track AI song is ready to download.</p>
        </div>
      </div>
      
      <div className="audio-tracks-container">
        {/* Final Mix */}
        <div className="audio-track">
          <label>🎛️ Final Mixed Song</label>
          <audio controls src={`${API_BASE}${task.file_url}`} className="custom-audio" />
          <a href={`${API_BASE}${task.file_url}`} download className="download-btn" title="Download Final Mix">
            📥 Mix
          </a>
        </div>

        {/* Isolated Vocals */}
        {task.vocals_url && (
          <div className="audio-track">
            <label>🎙️ Isolated Vocals</label>
            <audio controls src={`${API_BASE}${task.vocals_url}`} className="custom-audio" />
            <a href={`${API_BASE}${task.vocals_url}`} download className="download-btn download-secondary" title="Download Vocals">
              📥 Vocals
            </a>
          </div>
        )}

        {/* Isolated Beat */}
        {task.beat_url && (
          <div className="audio-track">
            <label>🎸 Isolated Beat</label>
            <audio controls src={`${API_BASE}${task.beat_url}`} className="custom-audio" />
            <a href={`${API_BASE}${task.beat_url}`} download className="download-btn download-secondary" title="Download Beat">
              📥 Beat
            </a>
          </div>
        )}
      </div>
    </div>
  )
}

function App() {
  const [prompt, setPrompt] = useState(() => localStorage.getItem('app_prompt') || '')
  const [genre, setGenre] = useState(() => localStorage.getItem('app_genre') || 'auto')
  const [language, setLanguage] = useState(() => localStorage.getItem('app_language') || 'hi')
  const [duration, setDuration] = useState(() => {
    const saved = localStorage.getItem('app_duration');
    return saved ? parseInt(saved, 10) : 15;
  })
  const [isGenerating, setIsGenerating] = useState(false)
  const [currentStep, setCurrentStep] = useState(null)
  const [stepLabel, setStepLabel] = useState('')
  const [progress, setProgress] = useState(0)
  
  const [lyrics, setLyrics] = useState(() => {
    const saved = localStorage.getItem('app_lyrics');
    return saved ? saved : null;
  })
  
  const [taskData, setTaskData] = useState(() => {
    const saved = localStorage.getItem('app_taskData');
    try {
      return saved ? JSON.parse(saved) : null;
    } catch {
      return null;
    }
  })
  
  const [error, setError] = useState(null)
  
  // Persist state to localStorage whenever it changes
  useEffect(() => {
    localStorage.setItem('app_prompt', prompt);
    localStorage.setItem('app_genre', genre);
    localStorage.setItem('app_language', language);
    localStorage.setItem('app_duration', duration.toString());
    
    if (lyrics) {
      localStorage.setItem('app_lyrics', lyrics);
    } else {
      localStorage.removeItem('app_lyrics');
    }
    
    if (taskData) {
      localStorage.setItem('app_taskData', JSON.stringify(taskData));
    } else {
      localStorage.removeItem('app_taskData');
    }
  }, [prompt, genre, language, duration, lyrics, taskData]);
  const pollRef = useRef(null)

  const stopPolling = useCallback(() => {
    if (pollRef.current) {
      clearInterval(pollRef.current)
      pollRef.current = null
    }
  }, [])

  const handleGenerate = async (e) => {
    e.preventDefault()
    if (!prompt || isGenerating) return

    // Reset state
    setIsGenerating(true)
    setTaskData(null)
    setLyrics(null)
    setError(null)
    setCurrentStep('lyrics')
    setStepLabel('⏳ Starting...')
    setProgress(5)

    try {
      const response = await fetch(`${API_BASE}/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt, duration, genre, language }),
      })

      if (!response.ok) throw new Error('Failed to start generation')

      const data = await response.json()
      const taskId = data.task_id

      // Poll for status every 2 seconds
      pollRef.current = setInterval(async () => {
        try {
          const statusRes = await fetch(`${API_BASE}/status/${taskId}`)
          if (!statusRes.ok) return

          const status = await statusRes.json()

          // Update UI from backend state
          if (status.step) setCurrentStep(status.step)
          if (status.step_label) setStepLabel(status.step_label)
          if (status.progress != null) setProgress(status.progress)
          if (status.lyrics) setLyrics(status.lyrics)

          if (status.status === 'completed') {
            stopPolling()
            setIsGenerating(false)
            setTaskData(status)
          } else if (status.status === 'error') {
            stopPolling()
            setIsGenerating(false)
            setError(status.error || 'Unknown error occurred')
          }
        } catch (pollErr) {
          console.error('Polling error:', pollErr)
        }
      }, 2000)
    } catch (err) {
      console.error('Generation error:', err)
      setIsGenerating(false)
      setError('Failed to connect to backend. Is the server running?')
    }
  }

  return (
    <div className="app-container">
      <header className="header">
        <div className="header-icon">🎵</div>
        <h1>AI Music Studio</h1>
        <p>Create complete songs with AI — Lyrics, Vocals & Beats</p>
      </header>

      <main style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
        {/* ── INPUT FORM ── */}
        <div className="glass-panel">
          <form onSubmit={handleGenerate} className="generate-form">
            <div className="input-group">
              <label htmlFor="prompt">Describe your song</label>
              <textarea
                id="prompt"
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder="A cozy and chill lo-fi hip hop beat with a soft saxophone melody..."
                rows="3"
                disabled={isGenerating}
              />
            </div>
            
            <div className="options-row" style={{ display: 'flex', gap: '2rem', flexWrap: 'wrap' }}>
              <div className="language-section" style={{ flex: 1, minWidth: '200px' }}>
                <label style={{ fontWeight: 600, fontSize: '0.95rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', display: 'block', marginBottom: '0.6rem' }}>
                  Vocals Language
                </label>
                <div className="language-toggle">
                  <button
                    type="button"
                    className={`lang-btn ${language === 'en' ? 'active' : ''}`}
                    onClick={() => setLanguage('en')}
                    disabled={isGenerating}
                  >
                    🇬🇧 English
                  </button>
                  <button
                    type="button"
                    className={`lang-btn ${language === 'hi' ? 'active' : ''}`}
                    onClick={() => setLanguage('hi')}
                    disabled={isGenerating}
                  >
                    🇮🇳 Hindi (Indian)
                  </button>
                </div>
              </div>

              <div style={{ flex: 2, minWidth: '300px' }}>
                <GenreSelector genre={genre} setGenre={setGenre} disabled={isGenerating} />
              </div>
            </div>

            <div className="duration-section">
              <label>Duration</label>
              <div className="duration-control">
                <input
                  type="range"
                  min="5"
                  max="30"
                  step="5"
                  value={duration}
                  onChange={(e) => setDuration(Number(e.target.value))}
                  className="duration-slider"
                  disabled={isGenerating}
                />
                <span className="duration-value">{duration}s</span>
              </div>
            </div>

            <div className="form-footer">
              <button
                type="submit"
                className={`generate-btn ${isGenerating ? 'generating' : ''}`}
                disabled={isGenerating || !prompt.trim()}
              >
                {isGenerating ? (
                  <>
                    <span className="spinning">🎵</span> Creating Song...
                  </>
                ) : (
                  <>🚀 Generate Song</>
                )}
              </button>
            </div>
          </form>
        </div>

        {/* ── STEP PROGRESS TRACKER ── */}
        {isGenerating && (
          <div className="glass-panel">
            <StepTracker currentStep={currentStep} />
            <div className="progress-section">
              <div className="progress-bar-container">
                <div
                  className="progress-bar-fill"
                  style={{ width: `${progress}%` }}
                />
              </div>
              <p className="progress-label">{stepLabel}</p>
            </div>
          </div>
        )}

        {/* ── LYRICS DISPLAY ── */}
        {lyrics && (
          <div className="glass-panel lyrics-panel">
            <h2>✍️ Generated Lyrics</h2>
            <div className="lyrics-text">{lyrics}</div>
          </div>
        )}

        {/* ── AUDIO RESULT ── */}
        {taskData?.status === 'completed' && taskData?.file_url && (
          <div className="glass-panel result-panel fade-in">
            <ResultPlayer task={taskData} />
          </div>
        )}

        {/* ── ERROR DISPLAY ── */}
        {error && !isGenerating && (
          <div className="glass-panel error-panel">
            <h2>❌ Generation Failed</h2>
            <p className="error-message">{error}</p>
          </div>
        )}
      </main>
    </div>
  )
}

export default App

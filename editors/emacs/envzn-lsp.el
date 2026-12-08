;;; envzn-lsp.el --- eglot client for the Envzn language server  -*- lexical-binding: t; -*-

;; DESIGN_QUEUE #30 Phase 2.
;;
;; NOT generated.  `editors/generate.py` owns `envzn-mode.el` (its font-lock is
;; derived from the compiler's token tables and a hand-edit there is
;; overwritten on the next regeneration), so the LSP wiring lives here instead.
;;
;; Install — add to your init file, after `envzn-mode` is on the load-path:
;;
;;     (add-to-list 'load-path "~/Developer/Envzn/editors/emacs")
;;     (require 'envzn-mode)
;;     (require 'envzn-lsp)
;;
;; Then `M-x eglot` in a .ev buffer, or let `envzn-lsp-autostart' do it.
;; Diagnostics are published on open and save; `C-x C-s` is what refreshes them.

;;; Code:

(require 'envzn-mode)

(defgroup envzn-lsp nil
  "Envzn language server integration."
  :group 'envzn)

(defcustom envzn-lsp-repo
  (expand-file-name "../.." (file-name-directory (or load-file-name buffer-file-name)))
  "Path to the Envzn checkout providing the server and the compiler."
  :type 'directory
  :group 'envzn-lsp)

(defcustom envzn-lsp-python "python3"
  "Interpreter used to run the server.  Stdlib only — no packages needed."
  :type 'string
  :group 'envzn-lsp)

(defcustom envzn-lsp-autostart t
  "Whether to start eglot automatically in `envzn-mode' buffers."
  :type 'boolean
  :group 'envzn-lsp)

(defun envzn-lsp-server-path ()
  "Absolute path to the language server entry point."
  (expand-file-name "editors/lsp/server.py" envzn-lsp-repo))

(defun envzn-lsp-contact (&optional _interactive)
  "The eglot contact for Envzn buffers."
  (list envzn-lsp-python (envzn-lsp-server-path)))

(with-eval-after-load 'eglot
  (add-to-list 'eglot-server-programs
               '(envzn-mode . envzn-lsp-contact)))

(defun envzn-lsp-maybe-start ()
  "Start eglot unless disabled or the server is missing."
  (when (and envzn-lsp-autostart
             (file-readable-p (envzn-lsp-server-path))
             (fboundp 'eglot-ensure))
    (eglot-ensure)))

(add-hook 'envzn-mode-hook #'envzn-lsp-maybe-start)

(provide 'envzn-lsp)
;;; envzn-lsp.el ends here

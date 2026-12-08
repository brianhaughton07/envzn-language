" Envzn LSP client registration for vim-lsp (DESIGN_QUEUE #30 Phase 2).
"
" NOT generated — `editors/generate.py` owns syntax/envzn.vim and
" ftdetect/envzn.vim, and hand-edits to those are overwritten. This file is
" hand-written and safe to edit.
"
" Install: source it from your vimrc AFTER vim-lsp loads, e.g.
"
"     let g:envzn_repo = expand('~/Developer/Envzn')
"     source ~/Developer/Envzn/editors/vim/lsp.vim
"
" Diagnostics arrive on open and save (the server does not analyse a delta), so
" `:w` is what refreshes them.

if !exists('g:envzn_repo')
  " Default to the checkout this file lives in: editors/vim/lsp.vim -> repo root
  let g:envzn_repo = fnamemodify(resolve(expand('<sfile>:p')), ':h:h:h')
endif

let s:envzn_server = g:envzn_repo . '/editors/lsp/server.py'
let s:envzn_python = get(g:, 'envzn_python', 'python3')

if !filereadable(s:envzn_server)
  echohl WarningMsg
  echomsg 'envzn-lsp: server not found at ' . s:envzn_server
  echohl None
  finish
endif

" Buffer-local mappings. vim-lsp binds NOTHING by default — without these,
" hover and quick fixes are reachable only as :LspHover / :LspCodeAction.
" Set g:envzn_lsp_no_mappings = 1 to keep your own scheme; existing buffer maps
" are never clobbered.
function! s:envzn_lsp_maps() abort
  if get(g:, 'envzn_lsp_no_mappings', 0)
    return
  endif
  " Completion is MANUAL in vim: <C-x><C-o> at the cursor. vim-lsp has no
  " as-you-type popup of its own — that needs asyncomplete.vim, which is a
  " separate plugin and your choice, not something this file should install.
  setlocal omnifunc=lsp#complete
  if empty(maparg('K', 'n'))
    nmap <buffer> K <plug>(lsp-hover)
  endif
  if empty(maparg('<leader>a', 'n'))
    nmap <buffer> <leader>a <plug>(lsp-code-action)
  endif
  if empty(maparg(']g', 'n'))
    nmap <buffer> ]g <plug>(lsp-next-diagnostic)
    nmap <buffer> [g <plug>(lsp-previous-diagnostic)
  endif
endfunction

augroup envzn_lsp
  autocmd!
  autocmd User lsp_setup call lsp#register_server({
        \ 'name': 'envzn-lsp',
        \ 'cmd': {server_info->[s:envzn_python, s:envzn_server]},
        \ 'allowlist': ['envzn'],
        \ })
  " vim-lsp keys off &filetype; ftdetect/envzn.vim sets it for *.ev.
  autocmd FileType envzn call s:envzn_lsp_maps()
augroup END

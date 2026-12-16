program drv
  use m_fparser
  implicit none
  type(t_fparser) :: f
  character(len=1024) :: expr
  real(p_k_fparse) :: x(4)
  integer :: ierr, ios, i, n
  character(len=2), dimension(4) :: v = (/'x1','x2','x3','t '/)
  read(*,*) n
  do
    read(*,'(A)',iostat=ios) expr
    if (ios /= 0) exit
    call setup(f, trim(expr), v, ierr)
    do i = 1, n
      read(*,*) x
      if (ierr /= 0) then
        write(*,*) 'ERR'
      else
        write(*,'(ES26.16E4)') eval(f, x)
      endif
    enddo
    call cleanup(f)
  enddo
end program
